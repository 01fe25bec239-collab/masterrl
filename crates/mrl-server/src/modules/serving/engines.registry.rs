//! The serving engines offered by this build.

use serde::Serialize;
use utoipa::ToSchema;

#[derive(Serialize, ToSchema)]
pub(crate) struct PlaygroundEngine {
    pub id: &'static str,
    pub label: &'static str,
    pub unavailable: Option<&'static str>,
}

pub(crate) const ENGINES: &[PlaygroundEngine] = &[
    PlaygroundEngine {
        id: "vllm",
        label: "vLLM · NVIDIA",
        unavailable: Some("NVIDIA serving is paused until its runtime is verified."),
    },
    PlaygroundEngine {
        id: "mlx",
        label: "MLX · Apple silicon",
        unavailable: None,
    },
    PlaygroundEngine {
        id: "hf-generate",
        label: "Hugging Face · CPU",
        unavailable: None,
    },
    // <mrl:entries P48>
    PlaygroundEngine {
        id: "llama_cpp",
        label: "llama.cpp · GGUF on CPU",
        unavailable: Some("This agent build cannot start GGUF sessions yet."),
    },
];
