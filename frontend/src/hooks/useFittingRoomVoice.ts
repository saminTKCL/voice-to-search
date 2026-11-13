"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ephemeralKeyFromSession,
  exchangeSdpWithOpenAI,
  friendlyConnectError,
  mintRealtimeSession,
  recommendFromConversation,
} from "@/lib/clientApi";
import type { ChatMessage, ProductCard } from "@/lib/types";

type MicMode = "" | "recording" | "speaking";

export type VoiceUiState = {
  status: string;
  micLabel: string;
  micMode: MicMode;
  recommending: boolean;
  products: ProductCard[];
  productIds: string[];
  emptyMessage: string;
  onMicClick: () => void;
  onNewSession: () => void;
};

export function useFittingRoomVoice(): VoiceUiState {
  const [status, setStatus] = useState("");
  const [micLabel, setMicLabel] = useState("Tap to speak");
  const [micMode, setMicMode] = useState<MicMode>("");
  const [recommending, setRecommending] = useState(false);
  const [products, setProducts] = useState<ProductCard[]>([]);
  const [productIds, setProductIds] = useState<string[]>([]);
  const [emptyMessage, setEmptyMessage] = useState(
    "Matched products appear here after a search.",
  );

  const pcRef = useRef<RTCPeerConnection | null>(null);
  const dcRef = useRef<RTCDataChannel | null>(null);
  const localStreamRef = useRef<MediaStream | null>(null);
  const remoteAudioRef = useRef<HTMLAudioElement | null>(null);
  const connectPromiseRef = useRef<Promise<void> | null>(null);
  const connectedRef = useRef(false);
  const listeningActiveRef = useRef(false);
  const recommendingRef = useRef(false);

  const conversationMessagesRef = useRef<ChatMessage[]>([]);
  const partialUserTranscriptRef = useRef("");
  const partialAssistantTranscriptRef = useRef("");
  const pendingUserTranscriptionPromiseRef = useRef<Promise<void> | null>(null);
  const resolvePendingUserTranscriptionRef = useRef<(() => void) | null>(null);
  /** OpenAI Realtime conversation item IDs (for wipe without tearing down WebRTC). */
  const realtimeItemIdsRef = useRef<string[]>([]);

  const cachedEphemeralKeyRef = useRef<string | null>(null);
  const cachedEphemeralAtRef = useRef(0);

  const setMicTracksEnabled = useCallback((enabled: boolean) => {
    const stream = localStreamRef.current;
    if (!stream) return;
    stream.getAudioTracks().forEach((track) => {
      track.enabled = Boolean(enabled);
    });
  }, []);

  const flushPartialTranscripts = useCallback(() => {
    const u = partialUserTranscriptRef.current.trim();
    if (u) {
      conversationMessagesRef.current.push({ role: "user", content: u });
      partialUserTranscriptRef.current = "";
    }
    const a = partialAssistantTranscriptRef.current.trim();
    if (a) {
      conversationMessagesRef.current.push({ role: "assistant", content: a });
      partialAssistantTranscriptRef.current = "";
    }
  }, []);

  const renderResults = useCallback((ids: string[], cards: ProductCard[]) => {
    const nextIds = Array.isArray(ids) ? ids.filter(Boolean) : [];
    setProductIds(nextIds);
    setProducts(Array.isArray(cards) ? cards.filter(Boolean) : []);
    if (!nextIds.length && !(cards && cards.length)) {
      setEmptyMessage("No matched products this turn.");
    } else {
      setEmptyMessage("");
    }
  }, []);

  const mintEphemeralKey = useCallback(async (force = false) => {
    const freshEnough = Date.now() - cachedEphemeralAtRef.current < 4 * 60 * 1000;
    if (!force && cachedEphemeralKeyRef.current && freshEnough) {
      return cachedEphemeralKeyRef.current;
    }
    const sessionData = await mintRealtimeSession({});
    const key = ephemeralKeyFromSession(sessionData);
    cachedEphemeralKeyRef.current = key;
    cachedEphemeralAtRef.current = Date.now();
    return key;
  }, []);

  const teardownRealtimeConnection = useCallback(() => {
    connectedRef.current = false;
    connectPromiseRef.current = null;
    listeningActiveRef.current = false;
    realtimeItemIdsRef.current = [];

    if (resolvePendingUserTranscriptionRef.current) {
      resolvePendingUserTranscriptionRef.current();
      resolvePendingUserTranscriptionRef.current = null;
      pendingUserTranscriptionPromiseRef.current = null;
    }

    if (dcRef.current) {
      try {
        dcRef.current.close();
      } catch {
        /* ignore */
      }
      dcRef.current = null;
    }
    if (pcRef.current) {
      try {
        pcRef.current.close();
      } catch {
        /* ignore */
      }
      pcRef.current = null;
    }
    if (localStreamRef.current) {
      localStreamRef.current.getTracks().forEach((t) => t.stop());
      localStreamRef.current = null;
    }
    if (remoteAudioRef.current) {
      try {
        remoteAudioRef.current.pause();
        remoteAudioRef.current.srcObject = null;
      } catch {
        /* ignore */
      }
      remoteAudioRef.current = null;
    }

    setMicMode("");
    setMicLabel("Tap to speak");
  }, []);

  const clearConversationMemory = useCallback(() => {
    conversationMessagesRef.current = [];
    partialUserTranscriptRef.current = "";
    partialAssistantTranscriptRef.current = "";
    if (resolvePendingUserTranscriptionRef.current) {
      resolvePendingUserTranscriptionRef.current();
      resolvePendingUserTranscriptionRef.current = null;
      pendingUserTranscriptionPromiseRef.current = null;
    }

    const dc = dcRef.current;
    if (dc?.readyState === "open") {
      try {
        dc.send(JSON.stringify({ type: "input_audio_buffer.clear" }));
        const ids = [...realtimeItemIdsRef.current];
        realtimeItemIdsRef.current = [];
        for (const itemId of ids) {
          if (!itemId) continue;
          dc.send(
            JSON.stringify({
              type: "conversation.item.delete",
              item_id: itemId,
            }),
          );
        }
      } catch {
        /* ignore — next turns still work; worst case history lingers until reconnect */
      }
    } else {
      realtimeItemIdsRef.current = [];
    }
  }, []);

  const handleRealtimeMessage = useCallback(
    (ev: MessageEvent) => {
      let msg: {
        type?: string;
        delta?: string;
        transcript?: string;
        item?: { id?: string };
        item_id?: string;
        error?: { message?: string };
      };
      try {
        msg = JSON.parse(String(ev.data));
      } catch {
        return;
      }
      if (!msg?.type) return;

      switch (msg.type) {
        case "input_audio_buffer.speech_started":
          if (listeningActiveRef.current) {
            setMicMode("recording");
            setStatus("Listening… (tap button when ready for products)");
          }
          partialUserTranscriptRef.current = "";
          pendingUserTranscriptionPromiseRef.current = new Promise((resolve) => {
            resolvePendingUserTranscriptionRef.current = resolve;
          });
          break;

        case "input_audio_buffer.speech_stopped":
          if (listeningActiveRef.current) {
            setStatus("Thinking… (tap button when ready for products)");
          }
          break;

        case "response.audio.delta":
        case "response.output_audio.delta":
          if (listeningActiveRef.current) {
            setMicMode("speaking");
            setStatus("Assistant speaking… (tap button to get products)");
          }
          break;

        case "response.audio.done":
        case "response.output_audio.done":
        case "response.done":
          if (listeningActiveRef.current && connectedRef.current) {
            setMicMode("recording");
            setStatus("Live — talk freely, tap button to get products");
          }
          break;

        case "conversation.item.created": {
          const id = String(msg.item?.id || "").trim();
          if (id && !realtimeItemIdsRef.current.includes(id)) {
            realtimeItemIdsRef.current.push(id);
          }
          break;
        }

        case "conversation.item.deleted": {
          const id = String(msg.item_id || "").trim();
          if (id) {
            realtimeItemIdsRef.current = realtimeItemIdsRef.current.filter((x) => x !== id);
          }
          break;
        }

        case "conversation.item.input_audio_transcription.delta": {
          const delta = String(msg.delta || "");
          if (delta) partialUserTranscriptRef.current += delta;
          break;
        }

        case "conversation.item.input_audio_transcription.completed": {
          const text = String(
            msg.transcript || partialUserTranscriptRef.current || "",
          ).trim();
          partialUserTranscriptRef.current = "";
          if (text) {
            conversationMessagesRef.current.push({ role: "user", content: text });
          }
          if (resolvePendingUserTranscriptionRef.current) {
            resolvePendingUserTranscriptionRef.current();
            resolvePendingUserTranscriptionRef.current = null;
            pendingUserTranscriptionPromiseRef.current = null;
          }
          break;
        }

        case "response.audio_transcript.delta":
        case "response.output_audio_transcript.delta": {
          const delta = String(msg.delta || "");
          if (delta) partialAssistantTranscriptRef.current += delta;
          break;
        }

        case "response.audio_transcript.done":
        case "response.output_audio_transcript.done": {
          const text = String(
            msg.transcript || partialAssistantTranscriptRef.current || "",
          ).trim();
          partialAssistantTranscriptRef.current = "";
          if (text) {
            conversationMessagesRef.current.push({
              role: "assistant",
              content: text,
            });
          }
          break;
        }

        case "error": {
          const errMsg = msg.error?.message || "Realtime error";
          console.warn("Realtime error event:", msg);
          if (listeningActiveRef.current) {
            setStatus(friendlyConnectError(errMsg));
          }
          break;
        }

        default:
          break;
      }
    },
    [],
  );

  const ensureRealtimeConnected = useCallback(
    async ({ unmuteOnReady = false }: { unmuteOnReady?: boolean } = {}) => {
      if (connectedRef.current && dcRef.current?.readyState === "open") {
        if (unmuteOnReady) {
          setMicTracksEnabled(true);
          if (remoteAudioRef.current) {
            remoteAudioRef.current.muted = false;
            void remoteAudioRef.current.play().catch(() => {});
          }
        }
        return;
      }

      if (connectPromiseRef.current) {
        await connectPromiseRef.current;
        if (unmuteOnReady && connectedRef.current) {
          setMicTracksEnabled(true);
          if (remoteAudioRef.current) {
            remoteAudioRef.current.muted = false;
            void remoteAudioRef.current.play().catch(() => {});
          }
        }
        return;
      }

      connectPromiseRef.current = (async () => {
        const hasLiveMic =
          localStreamRef.current &&
          localStreamRef.current.getAudioTracks().some((t) => t.readyState === "live");
        if (!hasLiveMic && !navigator.mediaDevices?.getUserMedia) {
          throw new Error(
            "Microphone needs HTTPS (or localhost). Open https://…:3000, not http://.",
          );
        }
        const [stream, ephemeralKey] = await Promise.all([
          hasLiveMic
            ? Promise.resolve(localStreamRef.current as MediaStream)
            : navigator.mediaDevices.getUserMedia({
                audio: {
                  echoCancellation: true,
                  noiseSuppression: true,
                  autoGainControl: true,
                },
              }),
          mintEphemeralKey(false),
        ]);
        localStreamRef.current = stream;
        setMicTracksEnabled(unmuteOnReady);

        const pc = new RTCPeerConnection();
        pcRef.current = pc;

        const remoteAudio = new Audio();
        remoteAudio.autoplay = true;
        remoteAudio.setAttribute("playsinline", "true");
        remoteAudio.muted = !unmuteOnReady;
        remoteAudioRef.current = remoteAudio;
        pc.ontrack = (e) => {
          if (remoteAudioRef.current && e.streams?.[0]) {
            remoteAudioRef.current.srcObject = e.streams[0];
            void remoteAudioRef.current.play().catch(() => {});
          }
        };

        stream.getAudioTracks().forEach((track) => pc.addTrack(track, stream));

        const dc = pc.createDataChannel("oai-events");
        dcRef.current = dc;
        const dcOpenPromise = new Promise<void>((resolve, reject) => {
          const t = setTimeout(() => {
            reject(new Error("Data channel timeout — WebRTC blocked on this network"));
          }, 10000);
          dc.addEventListener(
            "open",
            () => {
              clearTimeout(t);
              connectedRef.current = true;
              resolve();
            },
            { once: true },
          );
        });

        dc.addEventListener("message", handleRealtimeMessage);
        dc.addEventListener("close", () => {
          if (connectedRef.current) teardownRealtimeConnection();
        });
        pc.addEventListener("connectionstatechange", () => {
          if (!pcRef.current) return;
          const state = pcRef.current.connectionState;
          if (state === "failed" || state === "disconnected" || state === "closed") {
            if (connectedRef.current) teardownRealtimeConnection();
          }
        });

        const offer = await pc.createOffer();
        await pc.setLocalDescription(offer);
        const localSdp = offer.sdp || pc.localDescription?.sdp;
        if (!localSdp || !/m=audio/i.test(localSdp)) {
          throw new Error("Local SDP missing audio section");
        }

        const answerSdp = await exchangeSdpWithOpenAI(localSdp, ephemeralKey);
        await pc.setRemoteDescription({ type: "answer", sdp: answerSdp });
        await dcOpenPromise;
      })();

      try {
        await connectPromiseRef.current;
      } finally {
        connectPromiseRef.current = null;
      }
    },
    [handleRealtimeMessage, mintEphemeralKey, setMicTracksEnabled, teardownRealtimeConnection],
  );

  const recommendFromWholeConversation = useCallback(async () => {
    flushPartialTranscripts();

    const hasUserTurn = conversationMessagesRef.current.some(
      (m) => m.role === "user" && m.content,
    );
    if (!hasUserTurn && !conversationMessagesRef.current.length) {
      setStatus("No conversation captured yet. Tap to speak.");
      setMicLabel("Tap to speak");
      return;
    }

    recommendingRef.current = true;
    setRecommending(true);
    setMicMode("");
    setMicLabel("Thinking…");
    setStatus("Analyzing conversation & finding products…");

    try {
      const data = await recommendFromConversation({
        messages: conversationMessagesRef.current,
      });
      const cards = Array.isArray(data.products) ? data.products : [];
      const ids = cards
        .map((p) => String(p.productId || "").trim())
        .filter(Boolean);
      renderResults(ids, cards);

      const idsCount = cards.length;
      setStatus(
        idsCount
          ? `${idsCount} product${idsCount === 1 ? "" : "s"} recommended`
          : "No matching products found.",
      );
      // Fresh ask next time: wipe client + Realtime history, keep WebRTC warm for instant mic.
      clearConversationMemory();
    } catch (err) {
      console.error("Recommendation call failed", err);
      setStatus("Product recommendation failed. Tap to try again.");
    } finally {
      recommendingRef.current = false;
      setRecommending(false);
      setMicMode("");
      setMicLabel("Tap to speak");
    }
  }, [clearConversationMemory, flushPartialTranscripts, renderResults]);

  const activateConversation = useCallback(async () => {
    if (recommendingRef.current) return;

    if (connectedRef.current && dcRef.current?.readyState === "open") {
      listeningActiveRef.current = true;
      setMicTracksEnabled(true);
      if (remoteAudioRef.current) {
        remoteAudioRef.current.muted = false;
        void remoteAudioRef.current.play().catch(() => {});
      }
      setMicMode("recording");
      setMicLabel("Tap to get products");
      setStatus("Live — talk freely, tap button to get products");
      return;
    }

    listeningActiveRef.current = true;
    setMicMode("recording");
    setMicLabel("Tap to get products");
    setStatus("Live — speak now…");

    try {
      await ensureRealtimeConnected({ unmuteOnReady: true });
      if (listeningActiveRef.current && connectedRef.current) {
        setMicTracksEnabled(true);
        if (remoteAudioRef.current) {
          remoteAudioRef.current.muted = false;
          void remoteAudioRef.current.play().catch(() => {});
        }
        setMicMode("recording");
        setMicLabel("Tap to get products");
        setStatus("Live — talk freely, tap button to get products");
      }
    } catch (err) {
      console.error("Failed to start Realtime WebRTC session:", err);
      const detail = friendlyConnectError(
        err instanceof Error ? err.message : "unknown error",
      );
      cachedEphemeralKeyRef.current = null;
      teardownRealtimeConnection();
      setStatus(`Could not connect: ${detail}`);
    }
  }, [ensureRealtimeConnected, setMicTracksEnabled, teardownRealtimeConnection]);

  const pauseConversationAndRecommend = useCallback(async () => {
    listeningActiveRef.current = false;
    setMicTracksEnabled(false);
    if (remoteAudioRef.current) {
      remoteAudioRef.current.muted = true;
    }

    if (dcRef.current?.readyState === "open") {
      try {
        dcRef.current.send(JSON.stringify({ type: "response.cancel" }));
        dcRef.current.send(JSON.stringify({ type: "input_audio_buffer.commit" }));
      } catch {
        /* ignore */
      }
    }

    if (pendingUserTranscriptionPromiseRef.current) {
      setStatus("Finishing transcript…");
      await Promise.race([
        pendingUserTranscriptionPromiseRef.current,
        new Promise<void>((r) => setTimeout(r, 900)),
      ]);
    }

    await recommendFromWholeConversation();
  }, [recommendFromWholeConversation, setMicTracksEnabled]);

  const onMicClick = useCallback(() => {
    if (recommendingRef.current) return;
    if (listeningActiveRef.current) {
      void pauseConversationAndRecommend();
      return;
    }
    void activateConversation();
  }, [activateConversation, pauseConversationAndRecommend]);

  const onNewSession = useCallback(() => {
    teardownRealtimeConnection();
    conversationMessagesRef.current = [];
    partialUserTranscriptRef.current = "";
    partialAssistantTranscriptRef.current = "";
    realtimeItemIdsRef.current = [];
    cachedEphemeralKeyRef.current = null;
    setProducts([]);
    setProductIds([]);
    setEmptyMessage("Matched products appear here after a search.");
    setStatus("");
    void mintEphemeralKey(false).catch(() => {});
  }, [mintEphemeralKey, teardownRealtimeConnection]);

  useEffect(() => {
    void (async () => {
      try {
        await mintEphemeralKey(false);
        if (navigator.permissions?.query) {
          const perm = await navigator.permissions.query({
            name: "microphone" as PermissionName,
          });
          if (perm.state === "granted" && !localStreamRef.current) {
            localStreamRef.current = await navigator.mediaDevices.getUserMedia({
              audio: {
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true,
              },
            });
            setMicTracksEnabled(false);
          }
        }
      } catch {
        /* background warm is best-effort */
      }
    })();

    return () => {
      teardownRealtimeConnection();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- mount-only warm + cleanup
  }, []);

  return {
    status,
    micLabel,
    micMode,
    recommending,
    products,
    productIds,
    emptyMessage,
    onMicClick,
    onNewSession,
  };
}
