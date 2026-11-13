import type {
  ChatMessage,
  ConversationRecommendResponse,
  RealtimeSessionResponse,
} from "./types";

/** Empty = same origin (FastAPI on :8444). Dev can set https://127.0.0.1:8444 */
const API_BASE = (process.env.NEXT_PUBLIC_API_BASE_URL || "").replace(/\/$/, "");

function apiUrl(path: string): string {
  return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
}

const SESSION_PATH = "/v1/realtime/session";
const RECOMMEND_PATH = "/v1/recommend/from-conversation";

export async function mintRealtimeSession(
  body: { voice?: string; model?: string } = {},
): Promise<RealtimeSessionResponse> {
  const res = await fetch(apiUrl(SESSION_PATH), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const text = await res.text();
  if (!res.ok) {
    throw new Error(`session ${res.status}: ${text}`);
  }
  try {
    return JSON.parse(text) as RealtimeSessionResponse;
  } catch {
    throw new Error(`session parse failed: ${text.slice(0, 120)}`);
  }
}

export function ephemeralKeyFromSession(data: RealtimeSessionResponse): string {
  const key = data.value || data.client_secret?.value || "";
  if (!key) {
    throw new Error("Missing ephemeral client_secret from session response");
  }
  return key;
}

export async function recommendFromConversation(payload: {
  messages: ChatMessage[];
}): Promise<ConversationRecommendResponse> {
  const res = await fetch(apiUrl(RECOMMEND_PATH), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      messages: payload.messages,
    }),
  });
  if (!res.ok) {
    throw new Error(await res.text());
  }
  return (await res.json()) as ConversationRecommendResponse;
}

export async function exchangeSdpWithOpenAI(
  localSdp: string,
  ephemeralKey: string,
): Promise<string> {
  const sdpRes = await fetch("https://api.openai.com/v1/realtime/calls", {
    method: "POST",
    body: localSdp,
    headers: {
      Authorization: `Bearer ${ephemeralKey}`,
      "Content-Type": "application/sdp",
      Accept: "application/sdp",
    },
  });
  const answerText = await sdpRes.text();
  if (!sdpRes.ok) {
    throw new Error(`OpenAI SDP ${sdpRes.status}: ${answerText}`);
  }
  if (!answerText || !/^v=/m.test(answerText)) {
    throw new Error(`OpenAI returned non-SDP answer: ${answerText.slice(0, 160)}`);
  }
  return answerText;
}

export function friendlyConnectError(raw: unknown): string {
  const text = String(raw || "");
  if (/no credits remaining|insufficient_quota|billing/i.test(text)) {
    return "OpenAI account has no credits — add billing credits, then retry.";
  }
  if (/NotAllowedError|Permission denied|microphone/i.test(text)) {
    return "Microphone permission needed.";
  }
  if (/Microphone needs HTTPS/i.test(text)) {
    return text;
  }
  const clipped = text.replace(/\s+/g, " ").trim().slice(0, 160);
  return clipped || "unknown error";
}
