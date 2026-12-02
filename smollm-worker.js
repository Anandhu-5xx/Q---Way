import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";

let generator = null;
let embedder = null;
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
  const { type, reqId, payload } = event.data || {};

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

      // 1. Load neural semantic feature extractor for 384-dim dense vector embeddings
      if (!embedder) {
        try {
          embedder = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", {
            device: "wasm",
            dtype: "q8",
            progress_callback
          });
        } catch (e) {
          embedder = null;
        }
      }

      // 2. Load ScrollLLM (SmolLM2 Instruct) with automatic WebGPU -> WASM fallback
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
      self.postMessage({ type: "ERROR", reqId, error: err.message || String(err) });
    }
  }

  if (type === "EMBED_QUERY") {
    if (!embedder || !payload?.text) {
      self.postMessage({ type: "EMBEDDING_RESULT", reqId, embedding: null });
      return;
    }
    try {
      const out = await embedder(payload.text, { pooling: "mean", normalize: true });
      self.postMessage({
        type: "EMBEDDING_RESULT",
        reqId,
        embedding: Array.from(out.data)
      });
    } catch (e) {
      self.postMessage({ type: "EMBEDDING_RESULT", reqId, embedding: null });
    }
  }

  if (type === "EMBED_DOCS") {
    const docs = Array.isArray(payload?.docs) ? payload.docs : [];
    if (!embedder || !docs.length) {
      self.postMessage({ type: "BATCH_EMBEDDINGS_RESULT", reqId, embeddings: null });
      return;
    }
    try {
      const embeddings = [];
      for (const doc of docs) {
        const out = await embedder(doc, { pooling: "mean", normalize: true });
        embeddings.push(Array.from(out.data));
      }
      self.postMessage({ type: "BATCH_EMBEDDINGS_RESULT", reqId, embeddings });
    } catch (e) {
      self.postMessage({ type: "BATCH_EMBEDDINGS_RESULT", reqId, embeddings: null });
    }
  }

  if (type === "GENERATE_RAG") {
    if (!generator) {
      self.postMessage({ type: "ERROR", reqId, error: "ScrollLLM model is not loaded." });
      return;
    }

    const userPrompt = String(payload?.prompt || "").trim();
    const isGreeting = Boolean(payload?.isGreeting);
    const games = Array.isArray(payload?.retrievedGames) ? payload.retrievedGames.slice(0, 4) : [];
    const memories = payload?.userMemories || {};
    const memContext = Object.entries(memories)
      .map(([k, v]) => `${k.replace(/_/g, " ")}: ${v}`)
      .join(", ");

    let messages = [];
    if (isGreeting) {
      messages = [
        {
          role: "system",
          content:
            "You are Kiara, a friendly and fluent English assistant for Q-Way, a hub for free games, giveaways, and demos. Reply naturally in 1 to 2 warm sentences."
        },
        {
          role: "user",
          content: `${memContext ? `(User context: ${memContext}) ` : ""}${userPrompt}`
        }
      ];
    } else {
      const contextBlock = games
        .map(
          (g, idx) =>
            `${idx + 1}. ${g.title} — Type: ${g.freeType.toUpperCase()}, Platform: ${g.platform}, Storage: ${g.approxSize}, Mode: ${g.playMode}, Genre: ${g.genre}. Highlights: ${g.features}`
        )
        .join("\n");

      messages = [
        {
          role: "system",
          content:
            "You are Kiara, a fluent English game advisor using Retrieval-Augmented Generation. Answer the user's request directly in 2 to 3 natural, well-written sentences grounded strictly in the Retrieved Catalog Context below. Never invent game titles, sizes, or prices, and do not output bullet points or brackets."
        },
        {
          role: "user",
          content: `User Prompt: ${userPrompt}\n${memContext ? `User Preferences: ${memContext}\n` : ""}${payload?.relaxed ? "Note: No title met every strict filter simultaneously, so these are the closest semantic vector matches.\n" : ""}Retrieved Catalog Context:\n${contextBlock}`
        }
      ];
    }

    try {
      const output = await generator(messages, {
        max_new_tokens: 110,
        temperature: 0.4,
        top_p: 0.9,
        do_sample: true,
        repetition_penalty: 1.22,
        no_repeat_ngram_size: 3
      });

      let text = output?.[0]?.generated_text?.at(-1)?.content || "";
      text = text.split(/\n\s*[-*•\[]/)[0].trim();
      if (!text && games.length > 0) {
        text = `Based on your request, the best matches in Q-Way are ${games.map((g) => `${g.title} (${g.approxSize}, ${g.playMode})`).join(", ")}.`;
      }
      self.postMessage({ type: "RESULT", reqId, text });
    } catch (err) {
      self.postMessage({ type: "ERROR", reqId, error: err.message || String(err) });
    }
  }

  if (type === "UNLOAD") {
    if (generator && typeof generator.dispose === "function") {
      await generator.dispose().catch(() => {});
    }
    if (embedder && typeof embedder.dispose === "function") {
      await embedder.dispose().catch(() => {});
    }
    generator = null;
    embedder = null;
    activeModelId = null;
    self.postMessage({ type: "UNLOADED" });
  }
};
