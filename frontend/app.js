(() => {
  const thread = document.getElementById("thread");
  const micBtn = document.getElementById("micBtn");
  const micLabel = document.getElementById("micLabel");
  const newChat = document.getElementById("newChat");
  const status = document.getElementById("status");

  let sessionId = localStorage.getItem("fr_session_id") || null;
  let sessionToken = localStorage.getItem("fr_session_token") || null;
  let lastRecommendationId = null;
  let lastStateVersion = null;
  let busy = false;
  let mediaRecorder = null;
  let chunks = [];
  let currentAudio = null;
  let currentAudioUrl = null;
  let turnId = 0;
  let turnAbort = null;

  function isCurrentTurn(id) {
    return id === turnId;
  }

  function invalidateTurn() {
    turnId += 1;
    if (turnAbort) {
      try {
        turnAbort.abort();
      } catch (_) {
        /* ignore */
      }
      turnAbort = null;
    }
    busy = false;
    stopSpeech();
  }

  function beginTurn() {
    invalidateTurn();
    turnAbort = new AbortController();
    const id = turnId;
    return { id, signal: turnAbort.signal };
  }

  const REASON_CHIPS = [
    { id: "too_formal", label: "Too formal" },
    { id: "too_casual", label: "Too casual" },
    { id: "wrong_color", label: "Wrong color" },
    { id: "too_expensive", label: "Too expensive" },
    { id: "style_mismatch", label: "Style mismatch" },
  ];

  function setStatus(text) {
    if (!text) {
      status.hidden = true;
      status.textContent = "";
      return;
    }
    status.hidden = false;
    status.textContent = text;
  }

  function setMicLabel(text) {
    if (micLabel) micLabel.textContent = text;
  }

  function ensureEmpty() {
    if (thread.children.length) return;
    const el = document.createElement("div");
    el.className = "empty";
    el.id = "emptyState";
    el.innerHTML = ``;
    thread.appendChild(el);
  }

  function clearEmpty() {
    const el = document.getElementById("emptyState");
    if (el) el.remove();
  }

  function uuid() {
    if (crypto.randomUUID) return crypto.randomUUID();
    return `id_${Date.now()}_${Math.random().toString(16).slice(2)}`;
  }

  function stopSpeech() {
    if (currentAudio) {
      try {
        currentAudio.pause();
        currentAudio.src = "";
      } catch (_) {
        /* ignore */
      }
      currentAudio = null;
    }
    if (currentAudioUrl) {
      URL.revokeObjectURL(currentAudioUrl);
      currentAudioUrl = null;
    }
  }

  async function postImpressions(recommendationId, products, outfits) {
    if (!recommendationId || !sessionId || !sessionToken) return;
    const product_ids = (products || []).map((p) => p.productId).filter(Boolean);
    const outfit_ids = (outfits || []).map((o) => o.outfitId).filter(Boolean);
    if (!product_ids.length && !outfit_ids.length) return;
    try {
      await fetch(`/v1/recommendations/${encodeURIComponent(recommendationId)}/impressions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          session_token: sessionToken,
          product_ids,
          outfit_ids,
        }),
      });
    } catch (err) {
      console.warn("impression failed", err);
    }
  }

  async function sendFeedback(payload) {
    const res = await fetch("/v1/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: sessionId,
        session_token: sessionToken,
        recommendation_id: payload.recommendation_id || lastRecommendationId,
        state_version: lastStateVersion,
        ...payload,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }

  function applyFollowUp(data) {
    const follow = data && data.follow_up_recommendation;
    if (!follow) return;
    if (follow.session_id) {
      sessionId = follow.session_id;
      localStorage.setItem("fr_session_id", sessionId);
    }
    if (follow.session_token) {
      sessionToken = follow.session_token;
      localStorage.setItem("fr_session_token", sessionToken);
    }
    if (follow.recommendation_id) lastRecommendationId = follow.recommendation_id;
    if (follow.session && follow.session.state_version != null) {
      lastStateVersion = follow.session.state_version;
    }
    addMessage(
      "assistant",
      follow.message || "Here are some alternatives.",
      follow.products || [],
      follow.outfits || [],
      {
        recommendationId: follow.recommendation_id,
        stateVersion: follow.session && follow.session.state_version,
      }
    );
  }

  function makeFeedbackBar(ctx) {
    const bar = document.createElement("div");
    bar.className = "feedback-bar";

    const up = document.createElement("button");
    up.type = "button";
    up.className = "fb-btn";
    up.title = "Looks good";
    up.textContent = "👍";
    const down = document.createElement("button");
    down.type = "button";
    down.className = "fb-btn";
    down.title = "Not for me";
    down.textContent = "👎";

    const idem = uuid();
    let locked = false;

    async function rate(rating, extra = {}) {
      if (locked || !sessionToken || !ctx.recommendationId) return;
      locked = true;
      up.disabled = true;
      down.disabled = true;
      try {
        const data = await sendFeedback({
          idempotency_key: idem,
          scope: "product",
          signal_type: "thumbs",
          rating,
          product_id: ctx.productId,
          item_id: ctx.itemId || null,
          outfit_id: ctx.outfitId || null,
          recommendation_id: ctx.recommendationId,
          apply_to_session: true,
          request_refinement: !!extra.request_refinement,
          reasons: extra.reasons || [],
          comment: extra.comment || null,
        });
        bar.classList.add("done");
        if (extra.request_refinement || (extra.reasons && extra.reasons.length)) {
          setStatus("Refining…");
          applyFollowUp(data);
          setStatus("");
        } else if (rating <= 2) {
          promptRefine(bar, ctx, idem);
        }
      } catch (err) {
        console.error(err);
        locked = false;
        up.disabled = false;
        down.disabled = false;
        setStatus("Could not save feedback.");
      }
    }

    up.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      rate(5);
    });
    down.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      rate(1);
    });

    bar.appendChild(up);
    bar.appendChild(down);
    return bar;
  }

  function promptRefine(bar, ctx, idemBase) {
    if (bar.querySelector(".fb-refine")) return;
    const row = document.createElement("div");
    row.className = "fb-refine";
    const ask = document.createElement("span");
    ask.textContent = "Show something different?";
    const yes = document.createElement("button");
    yes.type = "button";
    yes.className = "fb-chip";
    yes.textContent = "Yes";
    const reasons = document.createElement("div");
    reasons.className = "fb-reasons";
    for (const chip of REASON_CHIPS) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "fb-chip";
      b.textContent = chip.label;
      b.addEventListener("click", async (e) => {
        e.preventDefault();
        e.stopPropagation();
        setStatus("Refining…");
        try {
          const data = await sendFeedback({
            idempotency_key: `${idemBase}_reason_${chip.id}`,
            scope: "product",
            signal_type: "thumbs",
            rating: 1,
            product_id: ctx.productId,
            item_id: ctx.itemId || null,
            outfit_id: ctx.outfitId || null,
            recommendation_id: ctx.recommendationId,
            reasons: [chip.id],
            request_refinement: true,
            apply_to_session: true,
          });
          applyFollowUp(data);
          row.remove();
        } catch (err) {
          console.error(err);
        } finally {
          setStatus("");
        }
      });
      reasons.appendChild(b);
    }
    yes.addEventListener("click", async (e) => {
      e.preventDefault();
      e.stopPropagation();
      setStatus("Refining…");
      try {
        const data = await sendFeedback({
          idempotency_key: `${idemBase}_refine`,
          scope: "product",
          signal_type: "thumbs",
          rating: 1,
          product_id: ctx.productId,
          item_id: ctx.itemId || null,
          outfit_id: ctx.outfitId || null,
          recommendation_id: ctx.recommendationId,
          request_refinement: true,
          apply_to_session: true,
        });
        applyFollowUp(data);
        row.remove();
      } catch (err) {
        console.error(err);
      } finally {
        setStatus("");
      }
    });
    row.appendChild(ask);
    row.appendChild(yes);
    row.appendChild(reasons);
    bar.appendChild(row);
  }

  function makeOutfitRating(ctx) {
    const wrap = document.createElement("div");
    wrap.className = "outfit-feedback";
    const label = document.createElement("span");
    label.textContent = "Outfit rating:";
    wrap.appendChild(label);
    const idem = uuid();
    for (let s = 1; s <= 5; s++) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "fb-star";
      btn.textContent = "★";
      btn.dataset.star = String(s);
      btn.addEventListener("click", async (e) => {
        e.preventDefault();
        e.stopPropagation();
        wrap.querySelectorAll(".fb-star").forEach((el) => {
          el.classList.toggle("on", Number(el.dataset.star) <= s);
          el.disabled = true;
        });
        try {
          const data = await sendFeedback({
            idempotency_key: idem,
            scope: "outfit",
            signal_type: "stars",
            rating: s,
            outfit_id: ctx.outfitId,
            recommendation_id: ctx.recommendationId,
            apply_to_session: true,
            request_refinement: s <= 2,
            reasons: s <= 2 ? ["outfit_poor"] : [],
          });
          if (s <= 2) {
            setStatus("Refining outfit…");
            applyFollowUp(data);
            setStatus("");
          }
        } catch (err) {
          console.error(err);
          wrap.querySelectorAll(".fb-star").forEach((el) => {
            el.disabled = false;
          });
        }
      });
      wrap.appendChild(btn);
    }
    return wrap;
  }

  function addUserTranscript(raw, normalized) {
    clearEmpty();
    const wrap = document.createElement("div");
    wrap.className = "msg user";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    const heard = (raw || "").trim() || (normalized || "").trim() || "(no speech detected)";
    bubble.textContent = heard;
    wrap.appendChild(bubble);
    if (normalized && raw && normalized.trim() !== raw.trim()) {
      const note = document.createElement("div");
      note.className = "asr-note";
      note.textContent = `Interpreted: ${normalized.trim()}`;
      wrap.appendChild(note);
    }
    const hint = document.createElement("div");
    hint.className = "asr-hint";
    hint.textContent = "If that looks wrong, tap the mic and speak again.";
    wrap.appendChild(hint);
    thread.appendChild(wrap);
    wrap.scrollIntoView({ behavior: "smooth", block: "end" });
  }

  function appendProductGrid(wrap, products, outfits, recommendationId, role) {
    if (outfits && outfits.length) {
      for (const outfit of outfits) {
        const label = document.createElement("div");
        label.className = "outfit-label";
        const completeness = outfit.completeness || "complete";
        label.textContent =
          completeness === "partial"
            ? "Partial suggestion (not a complete outfit)"
            : "Outfit";
        wrap.appendChild(label);
        if (role === "assistant" && outfit.outfitId && recommendationId) {
          wrap.appendChild(
            makeOutfitRating({
              outfitId: outfit.outfitId,
              recommendationId,
            })
          );
        }
      }
    }

    if (products && products.length) {
      const grid = document.createElement("div");
      grid.className = "products";
      for (const p of products) {
        const card = document.createElement("div");
        card.className = "product-wrap";
        const a = document.createElement("a");
        a.className = "product";
        a.href = p.url || "#";
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        const img = document.createElement("img");
        img.src = p.imageUrl;
        img.alt = p.title || "Product";
        img.loading = "lazy";
        const metaEl = document.createElement("div");
        metaEl.className = "product-meta";
        const roleLine = p.role
          ? `<div class="role">${escapeHtml(String(p.role))}</div>`
          : "";
        metaEl.innerHTML = `
          ${roleLine}
          <div class="title">${escapeHtml(p.title || "")}</div>
          <div class="brand">${escapeHtml(p.brandName || "")}</div>
          <div class="category">${escapeHtml(p.category || "")}</div>
          <div class="price">${p.currency === "BDT" ? "৳" : ""}${escapeHtml(String(p.price || ""))}</div>
        `;
        a.appendChild(img);
        a.appendChild(metaEl);
        card.appendChild(a);
        if (role === "assistant" && p.productId && recommendationId) {
          card.appendChild(
            makeFeedbackBar({
              productId: p.productId,
              itemId: p.item_id,
              outfitId: p.outfitId,
              recommendationId,
            })
          );
        }
        grid.appendChild(card);
      }
      wrap.appendChild(grid);
    }
  }

  function addMessage(role, text, products = [], outfits = [], meta = {}) {
    clearEmpty();
    const wrap = document.createElement("div");
    wrap.className = `msg ${role}`;
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text || "";
    wrap.appendChild(bubble);

    const recommendationId = meta.recommendationId || lastRecommendationId;
    appendProductGrid(wrap, products, outfits, recommendationId, role);
    thread.appendChild(wrap);
    wrap.scrollIntoView({ behavior: "smooth", block: "end" });

    if (role === "assistant" && recommendationId && (products.length || (outfits && outfits.length))) {
      postImpressions(recommendationId, products, outfits);
    }
    return wrap;
  }

  function updateAssistantMessage(wrap, text, products = [], outfits = [], meta = {}) {
    if (!wrap) {
      return addMessage("assistant", text, products, outfits, meta);
    }
    const bubble = wrap.querySelector(".bubble");
    if (bubble && text != null) bubble.textContent = text;
    wrap.querySelectorAll(".products, .outfit-label, .fb-bar, .outfit-rating").forEach((el) => {
      el.remove();
    });
    // feedback bars live inside product-wrap; removing .products is enough for cards
    wrap.querySelectorAll(".product-wrap").forEach((el) => el.remove());
    const recommendationId = meta.recommendationId || lastRecommendationId;
    appendProductGrid(wrap, products, outfits, recommendationId, "assistant");
    wrap.scrollIntoView({ behavior: "smooth", block: "end" });
    if (recommendationId && (products.length || (outfits && outfits.length))) {
      postImpressions(recommendationId, products, outfits);
    }
    return wrap;
  }

  async function readRecommendStream(res, onEvent) {
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        let event;
        try {
          event = JSON.parse(line);
        } catch (_) {
          continue;
        }
        await onEvent(event);
      }
    }
    const tail = buf.trim();
    if (tail) {
      try {
        await onEvent(JSON.parse(tail));
      } catch (_) {
        /* ignore */
      }
    }
  }

  function escapeHtml(s) {
    return s
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  async function playAudioBlob(blob, turn) {
    if (turn && !isCurrentTurn(turn.id)) return;
    stopSpeech();
    setStatus("Speaking… tap mic to interrupt");
    setMicLabel("Tap to interrupt");
    const url = URL.createObjectURL(blob);
    currentAudioUrl = url;
    const audio = new Audio(url);
    currentAudio = audio;
    try {
      await new Promise((resolve) => {
        audio.onended = () => {
          stopSpeech();
          resolve();
        };
        audio.onerror = () => {
          stopSpeech();
          resolve();
        };
        audio.play().catch(() => {
          stopSpeech();
          resolve();
        });
      });
    } finally {
      if (!turn || isCurrentTurn(turn.id)) {
        if (!currentAudio) {
          setStatus("");
          setMicLabel("Tap to speak");
        }
      }
    }
  }

  async function speak(text, language, turn) {
    if (turn && !isCurrentTurn(turn.id)) return;
    stopSpeech();
    setStatus("Speaking… tap mic to interrupt");
    setMicLabel("Tap to interrupt");
    try {
      const res = await fetch("/v1/speak", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, language: language || "en" }),
        signal: turn && turn.signal,
      });
      if (turn && !isCurrentTurn(turn.id)) return;
      if (!res.ok) {
        if (!turn || isCurrentTurn(turn.id)) {
          setStatus("");
          setMicLabel("Tap to speak");
        }
        return;
      }
      const blob = await res.blob();
      await playAudioBlob(blob, turn);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      stopSpeech();
      if (!turn || isCurrentTurn(turn.id)) {
        setStatus("");
        setMicLabel("Tap to speak");
      }
    }
  }

  function speakPrefetchedBase64(b64, turn) {
    try {
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const blob = new Blob([bytes], { type: "audio/mpeg" });
      return playAudioBlob(blob, turn);
    } catch (err) {
      console.warn("prefetched speech play failed", err);
      return Promise.resolve();
    }
  }

  function absorbSession(data) {
    sessionId = data.session_id;
    localStorage.setItem("fr_session_id", sessionId);
    if (data.session_token) {
      sessionToken = data.session_token;
      localStorage.setItem("fr_session_token", sessionToken);
    }
    if (data.recommendation_id) lastRecommendationId = data.recommendation_id;
    if (data.session && data.session.state_version != null) {
      lastStateVersion = data.session.state_version;
    }
  }

  async function sendVoice(blob) {
    const turn = beginTurn();
    busy = true;
    // Keep mic enabled so user can barge in / correct a bad transcript
    micBtn.disabled = false;
    setStatus("Transcribing… tap mic to redo");
    setMicLabel("Tap to redo");
    try {
      const fd = new FormData();
      const ext = (blob.type || "").includes("mp4") ? "speech.m4a" : "speech.webm";
      fd.append("file", blob, ext);
      const trRes = await fetch("/v1/transcribe", {
        method: "POST",
        body: fd,
        signal: turn.signal,
      });
      if (!isCurrentTurn(turn.id)) return;
      if (!trRes.ok) throw new Error(await trRes.text());
      const tr = await trRes.json();
      const raw = tr.transcript_raw || tr.transcript || "";
      const normalized = tr.transcript_normalized || null;
      if (!raw.trim()) throw new Error("empty transcript");
      addUserTranscript(raw, normalized);

      setStatus("Thinking… tap mic to correct");
      setMicLabel("Tap to correct");
      const recRes = await fetch("/v1/recommend/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/x-ndjson" },
        body: JSON.stringify({
          message: (normalized || raw).trim(),
          session_id: sessionId,
        }),
        signal: turn.signal,
      });
      if (!isCurrentTurn(turn.id)) return;
      if (!recRes.ok) throw new Error(await recRes.text());

      let assistantWrap = null;
      let companionText = "";
      let spokeCompanion = false;
      let gotFinal = false;

      await readRecommendStream(recRes, async (event) => {
        if (!isCurrentTurn(turn.id)) return;
        if (!event || !event.type) return;
        if (event.type === "error") {
          throw new Error((event.payload && event.payload.message) || "stream error");
        }
        if (event.type === "companion") {
          const c = event.payload || {};
          if (c.session_id) {
            sessionId = c.session_id;
            localStorage.setItem("fr_session_id", sessionId);
          }
          if (c.session_token) {
            sessionToken = c.session_token;
            localStorage.setItem("fr_session_token", sessionToken);
          }
          companionText = (c.message || "").trim();
          assistantWrap = addMessage("assistant", companionText || "…", [], [], {});
          if (c.searching) {
            setStatus("Finding matches…");
            setMicLabel("Tap to correct");
          }
          // Speak companion as soon as converse finishes (overlaps retrieve/judge)
          if (companionText && !spokeCompanion) {
            spokeCompanion = true;
            void speak(companionText, c.language || tr.language, turn);
          }
          return;
        }
        if (event.type === "final") {
          gotFinal = true;
          const data = event.payload || {};
          absorbSession(data);
          const finalText = (data.message || companionText || "").trim();
          assistantWrap = updateAssistantMessage(
            assistantWrap,
            finalText,
            data.products || [],
            data.outfits || [],
            {
              recommendationId: data.recommendation_id,
              stateVersion: data.session && data.session.state_version,
            }
          );
          setStatus("");
          setMicLabel("Tap to speak");
          // If finalize changed the line, re-speak; else keep companion audio (or use prefetch)
          const textChanged =
            companionText && finalText && companionText.trim() !== finalText.trim();
          if (textChanged) {
            if (data.speech_mp3_base64) {
              void speakPrefetchedBase64(data.speech_mp3_base64, turn);
            } else if (finalText) {
              void speak(
                finalText,
                (data.session && data.session.language) || tr.language,
                turn
              );
            }
          } else if (!spokeCompanion && finalText) {
            if (data.speech_mp3_base64) {
              void speakPrefetchedBase64(data.speech_mp3_base64, turn);
            } else {
              void speak(
                finalText,
                (data.session && data.session.language) || tr.language,
                turn
              );
            }
          }
        }
      });
      if (!gotFinal && isCurrentTurn(turn.id)) {
        throw new Error("incomplete recommend stream");
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (!isCurrentTurn(turn.id)) return;
      addMessage("assistant", "Something went wrong. Please try speaking again.");
      console.error(err);
      setStatus("Voice turn failed.");
      setMicLabel("Tap to speak");
    } finally {
      if (isCurrentTurn(turn.id)) {
        busy = false;
        micBtn.disabled = false;
        if (!currentAudio) setMicLabel("Tap to speak");
      }
    }
  }

  newChat.addEventListener("click", () => {
    invalidateTurn();
    if (mediaRecorder && mediaRecorder.state === "recording") {
      try {
        mediaRecorder.stop();
      } catch (_) {
        /* ignore */
      }
    }
    sessionId = null;
    sessionToken = null;
    lastRecommendationId = null;
    lastStateVersion = null;
    localStorage.removeItem("fr_session_id");
    localStorage.removeItem("fr_session_token");
    thread.innerHTML = "";
    ensureEmpty();
    setStatus("");
    setMicLabel("Tap to speak");
  });

  async function toggleMic() {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
      return;
    }
    // Barge-in: cancel transcribe / recommend / TTS so user can correct what was heard
    if (busy) {
      invalidateTurn();
      setStatus("");
      setMicLabel("Tap to speak");
    } else {
      stopSpeech();
      setStatus("");
      setMicLabel("Tap to speak");
    }

    try {
      // Speech-oriented capture: cleaner signal for ASR (quality), not a quality downgrade
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      chunks = [];
      const mimeCandidates = [
        "audio/webm;codecs=opus",
        "audio/webm",
        "audio/mp4",
      ];
      const mimeType = mimeCandidates.find((m) => window.MediaRecorder.isTypeSupported(m)) || "";
      // ~48kbps Opus is enough for clear speech; smaller upload without hurting ASR
      const recOpts = mimeType
        ? { mimeType, audioBitsPerSecond: 48000 }
        : { audioBitsPerSecond: 48000 };
      try {
        mediaRecorder = new MediaRecorder(stream, recOpts);
      } catch (_) {
        mediaRecorder = new MediaRecorder(stream);
      }
      mediaRecorder.ondataavailable = (e) => {
        if (e.data.size) chunks.push(e.data);
      };
      mediaRecorder.onstop = async () => {
        micBtn.classList.remove("recording");
        stream.getTracks().forEach((t) => t.stop());
        const blobType = mediaRecorder.mimeType || mimeType || "audio/webm";
        const blob = new Blob(chunks, { type: blobType });
        if (!blob.size) {
          setStatus("Could not hear that. Try again.");
          setMicLabel("Tap to speak");
          return;
        }
        await sendVoice(blob);
      };
      // timeslice: finalize chunks promptly when stopping (faster handoff to upload)
      mediaRecorder.start(250);
      micBtn.classList.add("recording");
      setStatus("Listening… tap mic to stop");
      setMicLabel("Listening…");
    } catch (err) {
      console.error(err);
      setStatus("Microphone permission needed.");
      setMicLabel("Tap to speak");
    }
  }

  micBtn.addEventListener("click", toggleMic);
  ensureEmpty();
})();
