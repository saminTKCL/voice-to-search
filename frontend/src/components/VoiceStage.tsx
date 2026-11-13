"use client";

import { useFittingRoomVoice } from "@/hooks/useFittingRoomVoice";
import { ProductResults } from "./ProductResults";

export function VoiceStage() {
  const ui = useFittingRoomVoice();

  return (
    <main className="voice-stage">
      <header className="voice-brand">
        <p className="brand">Fitting Room</p>
        <p className="tagline">Speak. Listen. Matched products.</p>
      </header>

      <button
        type="button"
        className={`mic-hero${ui.micMode ? ` ${ui.micMode}` : ""}`}
        title="Tap to speak"
        aria-label="Tap to speak"
        disabled={ui.recommending}
        onClick={ui.onMicClick}
      >
        <span className="mic-ring" aria-hidden="true" />
        <svg
          viewBox="0 0 24 24"
          width="40"
          height="40"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.7"
          aria-hidden="true"
        >
          <path d="M12 3a3 3 0 0 1 3 3v6a3 3 0 0 1-6 0V6a3 3 0 0 1 3-3z" />
          <path d="M19 11a7 7 0 0 1-14 0" />
          <path d="M12 18v3" />
        </svg>
        <span className="mic-label">{ui.micLabel}</span>
      </button>

      {ui.status ? <p className="voice-status">{ui.status}</p> : <p className="voice-status" />}

      <ProductResults
        products={ui.products}
        productIds={ui.productIds}
        emptyMessage={ui.emptyMessage}
        onNewSession={ui.onNewSession}
      />
    </main>
  );
}
