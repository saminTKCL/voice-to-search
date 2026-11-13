# VTO Visual Search API

Base: `http://<host>:8510` · Docs: `/docs` · Spec: `/openapi.json`  
Auth: `Authorization: Bearer <SEARCH_API_KEY>` (all except health)

---

## GET `/api/v1/health`

### Request

No body. No auth.

### Response

```json
{ "status": "ok", "model": "<embed model id>" }
```

---

## POST `/api/v1/detect`

### Request (`DetectIn`)

```json
{
  "image_base64": "<base64 or data:image/jpeg;base64,...>",
  "detector": "garment_detector_seg"
}
```

| field | required | default |
| --- | --- | --- |
| `image_base64` | yes | — |
| `detector` | no | `garment_detector_seg` |

### Response

```json
{
  "image": { "width": 800, "height": 1200 },
  "boxes": [
    {
      "index": 0,
      "label": "dress",
      "score": 0.91,
      "x1": 40,
      "y1": 20,
      "x2": 400,
      "y2": 520
    }
  ],
  "primary_index": 0,
  "box": {
    "index": 0,
    "label": "dress",
    "score": 0.91,
    "x1": 40,
    "y1": 20,
    "x2": 400,
    "y2": 520
  },
  "text": "",
  "same_category_only": true,
  "top_k": 12,
  "rejected": false,
  "detector": "garment_detector_seg"
}
```

---

## POST `/api/v1/search`

Page 1 runs embed + ANN once and caches a ranked list (≤ `limit`). Later pages use `search_id` only (no re-embed). Cache is in-memory TTL; never stores the photo. `DELETE /api/v1/search/{search_id}` drops early.

### Request — page 1

```json
{
  "image_base64": "<same as detect>",
  "box": { "label": "dress", "score": 0.9, "x1": 40, "y1": 20, "x2": 400, "y2": 520 },
  "same_category_only": true,
  "page": 1,
  "page_size": 20,
  "limit": 100
}
```

### Request — page 2+

```json
{ "search_id": "<from page 1>", "page": 2, "page_size": 20, "limit": 100 }
```

| field | required | default |
| --- | --- | --- |
| `image_base64` | page 1 | — |
| `search_id` | page 2+ | — |
| `page` | no | `1` |
| `page_size` | no | `20` (max 20) |
| `limit` | no | `100` (max 100) |

### Response

```json
{
  "search_id": "…",
  "results": [
    { "product_id": "…", "similarity": 0.92, "band": "closest" }
  ],
  "pagination": {
    "page": 1,
    "page_size": 20,
    "returned": 20,
    "total": 67,
    "total_pages": 4,
    "limit": 100,
    "has_next": true,
    "has_prev": false
  },
  "message": "…",
  "searchable": 12345
}
```

If only 6 hits: `total=6`, `has_next=false`. Expired `search_id` → `410`.

---

## POST `/api/v1/recommend`

Same pagination model with `recommend_id` (page 1 needs `product_id`).

### Request — page 1

```json
{ "product_id": "…", "page": 1, "page_size": 20, "limit": 100 }
```

### Request — page 2+

```json
{ "recommend_id": "…", "page": 2, "page_size": 20, "limit": 100 }
```

### Response

`recommend_id`, `results[]`, `pagination` (same shape as search).

---

# Voice to Search API

Base: `https://<host>:8444` (e.g. `https://160.25.184.100:8444`) · UI: `GET /`  
Auth: none (OpenAI key server-side; Realtime uses short-lived `ek_…`)  
Swagger: `/docs` · ReDoc: `/redoc` · OpenAPI: `/openapi.json`

---

## GET `/health`

### Request

No body.

### Response

```json
{ "status": "ok" }
```

---

## POST `/v1/realtime/session`

Mint ephemeral Realtime token for WebRTC.

### Request

```json
{}
```

| field | required | default |
| --- | --- | --- |
| `voice` | no | server default (`marin`; near-field noise reduction always on) |
| `model` | no | server default |

### Response

```json
{
  "value": "ek_...",
  "client_secret": { "value": "ek_..." },
  "expires_at": 1730000000,
  "model": "gpt-realtime-2.1-mini"
}
```

Use `value` or `client_secret.value`. Browser SDP → `https://api.openai.com/v1/realtime/calls` with `Bearer ek_...`.

---

## POST `/v1/recommend/from-conversation`

Conversation → matched products.

### Request

```json
{
  "messages": [
    { "role": "user", "content": "red kurta for men under 3000" }
  ]
}
```

| field | required | default |
| --- | --- | --- |
| `messages` | no* | `[]` |
| `conversation_text` | no* | `null` |

\*At least one of `messages` / `conversation_text`.  
`role` tells the filter who spoke (`user` vs `assistant`).

### Response

```json
{
  "products": [
    {
      "productId": "…",
      "similarity": 0.81,
      "garment": "kurta"
    }
  ]
}
```

Up to ~40 products per requested garment (`MAX_PRODUCTS`). At most `MAX_RECOMMEND_ITEMS` (default 4) garments per call. `garment` is the requested item from the conversation filter (not the catalog category label). Callers hydrate title/price/image elsewhere from `productId`.

### Errors

| status | when |
| --- | --- |
| `429` | Host at recommend capacity (`MAX_IN_FLIGHT_RECOMMEND`, default 8). Response includes `Retry-After: 2`. Retry after that many seconds. |
| `500` | Pipeline failure |
| `503` | Catalog not ready |

Admission is a local SQLite lease counter on the API host. It does not write to Postgres (embeddings) or SQL Server (VTO products); those stay read-only as before.
