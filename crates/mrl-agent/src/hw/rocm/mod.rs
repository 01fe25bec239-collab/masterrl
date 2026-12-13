//! Experimental Linux ROCm discovery. Read KFD and amdgpu counters directly so
//! inventory never loads a vendor library or waits on a CLI.
use super::{BackendInventory, GpuDevice, GpuSample, GpuVendor, HwBackend, HwEvent};
use crate::Result;
use std::{fs, path::Path};

/// AMD compute devices with a KFD render node and dedicated VRAM.
#[derive(Debug, Default)]
pub struct RocmBackend;

impl RocmBackend {
    /// Create a read-only host probe.
    pub fn new() -> Self {
        Self
    }

    fn probe(&self) -> Vec<(GpuDevice, GpuSample)> {
        if !cfg!(target_os = "linux") || !Path::new("/dev/kfd").exists() {
            return vec![];
        }
        discover(Path::new("/sys"))
    }
}

fn read(path: &Path, key: &str) -> Option<String> {
    let text = fs::read_to_string(path.join(key)).ok()?;
    let value = text.trim();
    (!value.is_empty()).then(|| value.to_owned())
}

fn discover(sys: &Path) -> Vec<(GpuDevice, GpuSample)> {
    let mut nodes = vec![];
    let root = sys.join("class/kfd/kfd/topology/nodes");
    let Ok(entries) = fs::read_dir(root) else {
        return vec![];
    };
    for node in entries.flatten() {
        let path = node.path();
        let Some(id) = read(&path, "gpu_id")
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|v| *v > 0)
        else {
            continue;
        };
        let Some(minor) = read(&path, "properties").and_then(|props| {
            props.lines().find_map(|line| {
                line.strip_prefix("drm_render_minor ")?
                    .trim()
                    .parse::<u32>()
                    .ok()
            })
        }) else {
            continue;
        };
        nodes.push((minor, id, read(&path, "name")));
    }
    nodes.sort_unstable();
    nodes.dedup_by_key(|v| v.0);
    let mut devices = vec![];
    for (minor, id, name) in nodes {
        let path = sys.join(format!("class/drm/renderD{minor}/device"));
        if read(&path, "vendor").as_deref() != Some("0x1002") {
            continue;
        }
        let counter = |key| read(&path, key).and_then(|v| v.parse::<u64>().ok());
        let (Some(total), Some(used)) = (
            counter("mem_info_vram_total"),
            counter("mem_info_vram_used"),
        ) else {
            continue;
        };
        if total == 0 || used > total {
            continue;
        }
        let bus = read(&path, "uevent").and_then(|v| {
            v.lines()
                .find_map(|s| s.strip_prefix("PCI_SLOT_NAME=").map(str::to_owned))
        });
        let uuid = format!("amd-kfd-{id}");
        let index = devices.len() as u32;
        let model = read(&path, "product_name")
            .or(name)
            .unwrap_or_else(|| "AMD GPU".into());
        let device = GpuDevice {
            index,
            backend: "rocm".into(),
            vendor: GpuVendor::Amd,
            uuid: uuid.clone(),
            model,
            compute_capability: None,
            memory_total_bytes: total,
            memory_free_bytes: total - used,
            driver_version: read(sys, "module/amdgpu/version"),
            cuda_version: None,
            ecc_enabled: None,
            pci_bus_id: bus,
            nvlink_peers: vec![],
            mig: None,
            experimental: true,
        };
        let sample = GpuSample {
            index,
            uuid,
            memory_used_bytes: used,
            memory_free_bytes: total - used,
            utilization_percent: counter("gpu_busy_percent")
                .filter(|v| *v <= 100)
                .map(|v| v as u32),
            temperature_c: None,
            power_watts: None,
            ecc_uncorrected: None,
            ecc_corrected: None,
            thermal_throttling: false,
        };
        devices.push((device, sample));
    }
    devices
}

impl HwBackend for RocmBackend {
    fn name(&self) -> &'static str {
        "rocm"
    }
    fn inventory(&self) -> Result<Option<BackendInventory>> {
        let devices: Vec<_> = self.probe().into_iter().map(|(d, _)| d).collect();
        Ok(devices
            .first()
            .map(|d| d.driver_version.clone())
            .map(|driver_version| BackendInventory {
                experimental: true,
                driver_version,
                devices,
                runtime_version: None,
            }))
    }
    fn sample(&self) -> Result<Vec<GpuSample>> {
        Ok(self.probe().into_iter().map(|(_, s)| s).collect())
    }
    fn drain_events(&self) -> Vec<HwEvent> {
        vec![]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_without_kfd() {
        let gpu = RocmBackend::new();
        if !cfg!(target_os = "linux") || !Path::new("/dev/kfd").exists() {
            assert!(gpu.inventory().unwrap().is_none());
            assert!(gpu.sample().unwrap().is_empty());
        }
        assert!(super::super::registry::backends()
            .iter()
            .any(|b| b.name() == "rocm"));
    }

    #[test]
    fn reads_only_compute_nodes_with_valid_vram() {
        let sys = tempfile::tempdir().unwrap();
        let root = sys.path();
        assert!(discover(root).is_empty());
        let node = root.join("class/kfd/kfd/topology/nodes/1");
        let card = root.join("class/drm/renderD128/device");
        fs::create_dir_all(&node).unwrap();
        fs::create_dir_all(&card).unwrap();
        fs::write(node.join("gpu_id"), "42\n").unwrap();
        fs::write(
            node.join("properties"),
            "cpu_cores_count 0\ndrm_render_minor 128\n",
        )
        .unwrap();
        for (key, value) in [
            ("vendor", "0x1002"),
            ("mem_info_vram_total", "1024"),
            ("mem_info_vram_used", "256"),
            ("gpu_busy_percent", "46"),
            ("uevent", "PCI_SLOT_NAME=0000:03:00.0\n"),
        ] {
            fs::write(card.join(key), value).unwrap();
        }
        let pairs = discover(root);
        let (gpu, sample) = &pairs[0];
        assert!(gpu.experimental);
        assert_eq!(gpu.uuid, sample.uuid);
        assert_eq!(gpu.pci_bus_id.as_deref(), Some("0000:03:00.0"));
        assert_eq!(gpu.memory_free_bytes, 768);
        assert_eq!(sample.utilization_percent, Some(46));
        fs::write(card.join("mem_info_vram_used"), "1025").unwrap();
        assert!(discover(root).is_empty());
        fs::write(card.join("mem_info_vram_used"), "0").unwrap();
        fs::write(node.join("gpu_id"), "0").unwrap();
        assert!(discover(root).is_empty());
    }
}
