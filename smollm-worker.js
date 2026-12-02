import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";

let generator = null;
let activeModelId = null;

self.onmessage = async (event) => {
  const { type, payload } = event.data || {};

  if (type === "LOAD") {
    const modelId = payload?.modelId || "HuggingFaceTB/SmolLM2-360M-Instruct";
    if (generator && activeModelId === modelId) {
      self.postMessage({ type: "LOADED", modelId });
      return;
    }

    try {
      self.postMessage({ type: "PROGRESS", text: `Initializing ${modelId}...` });
      const hasGpu = typeof navigator !== "undefined" && !!navigator.gpu;
      generator = await pipeline("text-generation", modelId, {
        device: hasGpu ? "webgpu" : "wasm",
        dtype: hasGpu ? "q4f16" : "q8",
        progress_callback: (p) => {
          if (p && p.status) {
            self.postMessage({
              type: "PROGRESS",
              text: `${p.status}${p.file ? `: ${p.file}` : ""}`
            });
          }
        }
      });
      activeModelId = modelId;
      self.postMessage({ type: "LOADED", modelId });
    } catch (err) {
      self.postMessage({ type: "ERROR", error: err.message || String(err) });
    }
  }

  if (type === "GENERATE") {
    if (!generator) {
      self.postMessage({ type: "ERROR", error: "SmolLM2 model is not loaded." });
      return;
    }

    const messages = [
      {
        role: "system",
        content: "You recommend free games, giveaways, and demos strictly from the provided JSON candidates. Never invent sizes, prices, or game titles."
      },
      {
        role: "user",
        content: `Prompt: "${payload?.prompt || ""}"\nMax Storage GB: ${payload?.maxStorageGB ?? "any"}\nCandidates: ${JSON.stringify(payload?.topGames || [])}\nGive a concise comparison and pick the best match.`
      }
    ];

    try {
      const output = await generator(messages, {
        max_new_tokens: 160,
        temperature: 0.4,
        do_sample: true
      });
      const text = output?.[0]?.generated_text?.at(-1)?.content || String(output?.[0]?.generated_text || "");
      self.postMessage({ type: "RESULT", text });
    } catch (err) {
      self.postMessage({ type: "ERROR", error: err.message || String(err) });
    }
  }

  if (type === "UNLOAD") {
    if (generator && typeof generator.dispose === "function") {
      await generator.dispose().catch(() => {});
    }
    generator = null;
    activeModelId = null;
    self.postMessage({ type: "UNLOADED" });
  }
};
