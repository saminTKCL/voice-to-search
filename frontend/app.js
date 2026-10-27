(() => {
  const thread = document.getElementById("thread");
  const form = document.getElementById("composer");
  const input = document.getElementById("input");
  const micBtn = document.getElementById("micBtn");
  const newChat = document.getElementById("newChat");
  const status = document.getElementById("status");

  let sessionId = localStorage.getItem("fr_session_id") || null;
  let sessionToken = localStorage.getItem("fr_session_token") || null;
  let lastRecommendationId = null;
  let lastStateVersion = null;
  let busy = false;
  let mediaRecorder = null;
  let chunks = [];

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

  function ensureEmpty() {
    if (thread.children.length) return;
    const el = document.createElement("div");
    el.className = "empty";
    el.id = "emptyState";
    el.innerHTML = `<h2>Describe what you want to wear</h2>
      <p>English, বাংলা, or Banglish. I’ll search real clothing photos from the catalog.</p>`;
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

  function makePairwise(products, recommendationId) {
    if (!products || products.length < 2) return null;
    const a = products[0];
    const b = products[1];
    if (!a.productId || !b.productId) return null;
    const row = document.createElement("div");
    row.className = "pairwise";
    row.innerHTML = `<span>Which do you prefer?</span>`;
    const idem = uuid();
    function mk(label, preferred, less) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "fb-chip";
      btn.textContent = label;
      btn.addEventListener("click", async (e) => {
        e.preventDefault();
        e.stopPropagation();
        row.querySelectorAll("button").forEach((el) => {
          el.disabled = true;
        });
        try {
          await sendFeedback({
            idempotency_key: idem,
            scope: "preference",
            signal_type: "preference",
            preferred_product_id: preferred,
            less_preferred_product_id: less,
            recommendation_id: recommendationId,
            apply_to_session: true,
            request_refinement: false,
          });
          row.classList.add("done");
        } catch (err) {
          console.error(err);
          row.querySelectorAll("button").forEach((el) => {
            el.disabled = false;
          });
        }
      });
      return btn;
    }
    row.appendChild(mk("Left", a.productId, b.productId));
    row.appendChild(mk("Right", b.productId, a.productId));
    return row;
  }

  function addMessage(role, text, products = [], outfits = [], meta = {}) {
    clearEmpty();
    const wrap = document.createElement("div");
    wrap.className = `msg ${role}`;
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    wrap.appendChild(bubble);

    const recommendationId = meta.recommendationId || lastRecommendationId;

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
      if (role === "assistant" && products.length >= 2 && recommendationId) {
        const pair = makePairwise(products, recommendationId);
        if (pair) wrap.appendChild(pair);
      }
    }
    thread.appendChild(wrap);
    wrap.scrollIntoView({ behavior: "smooth", block: "end" });

    if (role === "assistant" && recommendationId && (products.length || (outfits && outfits.length))) {
      postImpressions(recommendationId, products, outfits);
    }
  }

  function escapeHtml(s) {
    return s
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  async function speak(text, language) {
    try {
      const res = await fetch("/v1/speak", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, language: language || "en" }),
      });
      if (!res.ok) return;
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audio.play().catch(() => {});
    } catch (_) {
      /* optional */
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

  async function sendText(text, { fromVoice = false } = {}) {
    if (!text || busy) return;
    busy = true;
    form.querySelector(".send").disabled = true;
    addMessage("user", text);
    setStatus("Searching the catalog…");
    try {
      const res = await fetch("/v1/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, message: text }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      absorbSession(data);
      addMessage("assistant", data.message, data.products || [], data.outfits || [], {
        recommendationId: data.recommendation_id,
        stateVersion: data.session && data.session.state_version,
      });
      if (fromVoice && data.message) {
        speak(data.message, data.session && data.session.language);
      }
    } catch (err) {
      addMessage("assistant", "Something went wrong. Please try again.");
      console.error(err);
    } finally {
      busy = false;
      form.querySelector(".send").disabled = false;
      setStatus("");
      input.focus();
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = input.value.trim();
    input.value = "";
    sendText(text);
  });

  newChat.addEventListener("click", () => {
    sessionId = null;
    sessionToken = null;
    lastRecommendationId = null;
    lastStateVersion = null;
    localStorage.removeItem("fr_session_id");
    localStorage.removeItem("fr_session_token");
    thread.innerHTML = "";
    ensureEmpty();
    input.focus();
  });

  async function toggleMic() {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      chunks = [];
      mediaRecorder = new MediaRecorder(stream);
      mediaRecorder.ondataavailable = (e) => {
        if (e.data.size) chunks.push(e.data);
      };
      mediaRecorder.onstop = async () => {
        micBtn.classList.remove("recording");
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunks, { type: "audio/webm" });
        setStatus("Transcribing…");
        const fd = new FormData();
        fd.append("file", blob, "speech.webm");
        try {
          const res = await fetch("/v1/transcribe", { method: "POST", body: fd });
          if (!res.ok) throw new Error(await res.text());
          const data = await res.json();
          const heard = data.transcript || data.transcript_raw;
          if (heard) {
            if (data.transcript_raw && data.transcript_normalized && data.transcript_raw !== data.transcript) {
              setStatus(`Heard: ${data.transcript_raw}`);
            }
            await sendText(heard, { fromVoice: true });
          } else {
            setStatus("Could not hear that. Try again.");
          }
        } catch (err) {
          console.error(err);
          setStatus("Transcription failed.");
        }
      };
      mediaRecorder.start();
      micBtn.classList.add("recording");
      setStatus("Listening… tap mic to stop");
    } catch (err) {
      console.error(err);
      setStatus("Microphone permission needed.");
    }
  }

  micBtn.addEventListener("click", toggleMic);
  ensureEmpty();
})();
