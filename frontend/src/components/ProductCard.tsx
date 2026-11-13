import type { ProductCard as ProductCardType } from "@/lib/types";

export function ProductCard({ item }: { item: ProductCardType }) {
  const sim =
    typeof item.similarity === "number" ? item.similarity.toFixed(2) : null;
  return (
    <article className="product-card">
      <div className="product-body">
        <div className="product-meta">
          <span className="product-badge">{item.garment || "Apparel"}</span>
          {sim ? <span className="product-price">sim {sim}</span> : null}
        </div>
        <h3 className="product-title">{item.productId || "Unknown product"}</h3>
      </div>
    </article>
  );
}
