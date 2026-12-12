//! The network identity and deadlines for one agent-supervised trainer.
mod network;

use crate::attempts::spec::Placement;
use std::{
    collections::{BTreeMap, BTreeSet},
    net::{IpAddr, SocketAddr},
    time::Duration,
};

/// A distributed launch is invalid, or its worker has lost its lease.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// Missing, inconsistent or untrusted placement.
    #[error("Select one distinct address per rank and rerun Link Doctor on this network.")]
    Route,
    /// The measured device is no longer usable.
    #[error("The network interface changed. Run Link Doctor again on this machine.")]
    Interface,
    /// Fencing always wins over a slow barrier.
    #[error("This machine lost its training lease. Stop its worker and reconnect.")]
    Fenced,
    /// A rank failed to start.
    #[error("The machines did not start together. Check the network and retry.")]
    Timeout,
}

/// A validated peer allow-list. TCP collectives also use dynamic ports on these peers.
#[derive(Debug)]
pub struct Rendezvous {
    /// This rank's address.
    pub local: IpAddr,
    /// Measured peer addresses, excluding the local machine.
    pub peers: BTreeSet<IpAddr>,
    /// Rank zero's TCP store.
    pub master: SocketAddr,
    /// Exact environment additions for the trainer process.
    pub env: BTreeMap<String, String>,
    /// True when only this rank can publish metrics or a checkpoint.
    pub writer: bool,
    /// Deadline for the prepare/start exchange.
    pub barrier: Duration,
    /// Timeout passed to the worker's collective backend.
    pub collective: Duration,
}

impl Rendezvous {
    /// Validate a LaunchAttempt against the live inventory before reporting Prepared.
    pub fn from_placement(p: &Placement, interfaces: &[String], gpu: bool) -> Result<Self, Error> {
        let fields = &p.role_endpoints;
        let get = |key: &str| fields.get(key).map(String::as_str).ok_or(Error::Route);
        let ip = |v: &str| -> Result<IpAddr, Error> {
            let a: IpAddr = v.parse().map_err(|_| Error::Route)?;
            if (a.is_loopback() && (gpu || p.world_size != 2))
                || a.is_unspecified()
                || a.is_multicast()
                || matches!(a,IpAddr::V4(v) if v.is_broadcast())
                || matches!(a,IpAddr::V6(v) if v.to_ipv4_mapped().is_some())
            {
                return Err(Error::Route);
            }
            Ok(a)
        };
        if !(2..=16).contains(&p.world_size) || p.node_rank >= p.world_size {
            return Err(Error::Route);
        }
        let local = ip(get("local_addr")?)?;
        let host = ip(get("master_addr")?)?;
        let port: u16 = get("master_port")?.parse().map_err(|_| Error::Route)?;
        let mut peers = BTreeSet::new();
        for v in get("peers")?.split(',') {
            let a = ip(v)?;
            if (a == local && !local.is_loopback())
                || a.is_loopback() != local.is_loopback()
                || a.is_ipv4() != local.is_ipv4()
                || !peers.insert(a)
                || peers.len() >= p.world_size as usize
            {
                return Err(Error::Route);
            }
        }
        let writer = p.node_rank == 0;
        if port < 1024
            || peers.len() + 1 != p.world_size as usize
            || (writer && host != local)
            || (!writer && !peers.contains(&host))
        {
            return Err(Error::Route);
        }
        let wifi: bool = get("wifi")?.parse().map_err(|_| Error::Route)?;
        let mut env = BTreeMap::from([
            ("MASTER_ADDR".into(), host.to_string()),
            ("MASTER_PORT".into(), port.to_string()),
            ("WORLD_SIZE".into(), p.world_size.to_string()),
            ("RANK".into(), p.node_rank.to_string()),
            ("LOCAL_RANK".into(), "0".into()),
            ("LOCAL_WORLD_SIZE".into(), "1".into()),
        ]);
        let iface = get("interface")?;
        if gpu || !iface.is_empty() {
            if iface.is_empty()
                || iface.len() > 64
                || !iface
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
                || !interfaces.iter().any(|s| s == iface)
            {
                return Err(Error::Interface);
            }
            env.insert("GLOO_SOCKET_IFNAME".into(), iface.into());
            if gpu {
                env.insert("NCCL_NET".into(), "Socket".into());
                env.insert("NCCL_SOCKET_IFNAME".into(), format!("={iface}"));
                env.insert("NCCL_IB_DISABLE".into(), "1".into());
                env.insert("TORCH_NCCL_ASYNC_ERROR_HANDLING".into(), "1".into());
            }
        }
        Ok(Self {
            local,
            peers,
            master: SocketAddr::new(host, port),
            writer,
            env,
            barrier: Duration::from_secs(if wifi { 1800 } else { 900 }),
            collective: Duration::from_secs(if wifi { 600 } else { 180 }),
        })
    }
    /// Match the actual local address and device before starting a worker.
    pub(crate) fn local_route(p: &Placement, gpu: bool) -> Result<Self, Error> {
        let local: IpAddr = p
            .role_endpoints
            .get("local_addr")
            .and_then(|v| v.parse().ok())
            .ok_or(Error::Route)?;
        let devices = sysinfo::Networks::new_with_refreshed_list().map_err(|_| Error::Interface)?;
        let interfaces: Vec<_> = devices
            .iter()
            .filter(|(_, device)| device.ip_networks().iter().any(|v| v.addr == local))
            .map(|(name, _)| name.to_string_lossy().into_owned())
            .collect();
        if interfaces.is_empty()
            || p.role_endpoints
                .get("interface")
                .is_none_or(String::is_empty)
        {
            return Err(Error::Interface);
        }
        Self::from_placement(p, &interfaces, gpu)
    }

    /// Check the persisted attempt age and P20's lease on each heartbeat and reconnect.
    /// A duplicate StartAttempt cannot reset the clock or reopen a fenced lease.
    pub fn check_health(
        &self,
        age: Duration,
        started: bool,
        lease_live: bool,
    ) -> Result<(), Error> {
        if !lease_live {
            return Err(Error::Fenced);
        }
        if !started && age >= self.barrier {
            return Err(Error::Timeout);
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn placement() -> Placement {
        Placement {
            world_size: 2,
            node_rank: 1,
            role_endpoints: [
                ("master_addr", "10.0.0.1"),
                ("master_port", "29500"),
                ("peers", "10.0.0.1"),
                ("local_addr", "10.0.0.2"),
                ("interface", "eth0"),
                ("wifi", "true"),
            ]
            .map(|(k, v)| (k.into(), v.into()))
            .into(),
        }
    }
    #[test]
    fn loopback_is_only_for_two_cpu_ranks_on_the_same_host() {
        let mut p = placement();
        for key in ["master_addr", "local_addr", "peers"] {
            p.role_endpoints.insert(key.into(), "127.0.0.1".into());
        }
        let parse = |p: &Placement, gpu| Rendezvous::from_placement(p, &["eth0".into()], gpu);
        assert!(parse(&p, true).is_err());
        assert!(!parse(&p, false).unwrap().writer);
        p.node_rank = 0;
        assert!(parse(&p, false).unwrap().writer);
        p.role_endpoints.insert("peers".into(), "10.0.0.1".into());
        assert!(parse(&p, false).is_err());
        p.world_size = 3;
        p.role_endpoints
            .insert("peers".into(), "127.0.0.1,127.0.0.2".into());
        assert!(parse(&p, false).is_err());
    }

    #[test]
    fn only_the_measured_network_and_live_lease_are_accepted() {
        let parse = |p: &Placement| Rendezvous::from_placement(p, &["eth0".into()], true);
        let mut p = placement();
        let r = parse(&p).unwrap();
        assert!(!r.writer);
        assert_eq!(r.env["NCCL_SOCKET_IFNAME"], "=eth0");
        assert_eq!(r.env["NCCL_NET"], "Socket");
        assert_eq!(r.collective, Duration::from_secs(600));
        assert_eq!(r.check_health(r.barrier, false, true), Err(Error::Timeout));
        assert_eq!(r.check_health(r.barrier, true, false), Err(Error::Fenced));
        assert!(r.check_health(r.barrier, true, true).is_ok());
        for (key, value) in [
            ("interface", "^lo"),
            ("master_addr", "localhost"),
            ("master_port", "80"),
            ("local_addr", "10.0.0.1"),
            ("peers", "10.0.0.1,10.0.0.1"),
            ("peers", "10.0.0.3"),
        ] {
            let mut bad = p.clone();
            bad.role_endpoints.insert(key.into(), value.into());
            assert!(parse(&bad).is_err());
        }
        p.node_rank = 0;
        assert!(parse(&p).is_err());
        p.node_rank = 2;
        assert!(parse(&p).is_err());
    }
}
