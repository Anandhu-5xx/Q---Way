import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";

let generator = null;
let activeModelId = null;

async function resolveDeviceAndDtype() {
  if (typeof navigator !== "undefined" && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        return { device: "webgpu", dtype: "q4f16" };
      }
    } catch (e) {
      // Fall through to WASM
    }
  }
  return { device: "wasm", dtype: "q8" };
}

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
      let { device, dtype } = await resolveDeviceAndDtype();

      const progress_callback = (p) => {
        if (p && p.status) {
          self.postMessage({
            type: "PROGRESS",
            text: `${p.status}${p.file ? `: ${p.file}` : ""}`
          });
        }
      };

      try {
        generator = await pipeline("text-generation", modelId, {
          device,
          dtype,
          progress_callback
        });
      } catch (gpuErr) {
        if (device === "webgpu") {
          self.postMessage({
            type: "PROGRESS",
            text: "WebGPU adapter unavailable; falling back to WASM..."
          });
          device = "wasm";
          dtype = "q8";
          generator = await pipeline("text-generation", modelId, {
            device,
            dtype,
            progress_callback
          });
        } else {
          throw gpuErr;
        }
      }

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

    const topGames = Array.isArray(payload?.topGames) ? payload.topGames.slice(0, 4) : [];

    if (topGames.length === 0) {
      self.postMessage({
        type: "RESULT",
        text: "No free games or demos in your local catalog matched all of those filters."
      });
      return;
    }

    const facts = topGames
      .map(
        (g, idx) =>
          `${idx + 1}. ${g.title} (${g.freeType.toUpperCase()}, ${g.platform}, ${g.approxSize}, ${g.playMode})`
      )
      .join("\n");

    const messages = [
      {
        role: "system",
        content:
          "Write 2 short sentences comparing ONLY the numbered games provided. Do not use bullet points, brackets, or lists. Do not mention any other games."
      },
      {
        role: "user",
        content: `User request: ${payload?.prompt || "free games"}\nVerified matches:\n${facts}`
      }
    ];

    try {
      const output = await generator(messages, {
        max_new_tokens: 90,
        temperature: 0.35,
        top_p: 0.9,
        do_sample: true,
        repetition_penalty: 1.22,
        no_repeat_ngram_size: 3
      });

      let text = output?.[0]?.generated_text?.at(-1)?.content || "";
      text = text.split(/\n\s*[-*•\[]/)[0].trim();
      if (!text) {
        text = `Top matches: ${topGames.map((g) => `${g.title} (${g.approxSize})`).join(", ")}.`;
      }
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
