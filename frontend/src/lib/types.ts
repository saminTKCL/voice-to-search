export type ChatMessage = {
  role: "user" | "assistant" | string;
  content: string;
};

export type ProductCard = {
  productId?: string;
  similarity?: number;
  garment?: string;
};

export type ConversationRecommendResponse = {
  products: ProductCard[];
};

export type RealtimeSessionResponse = {
  value?: string;
  client_secret?: { value?: string };
  expires_at?: number;
  model?: string;
  session?: Record<string, unknown>;
};
