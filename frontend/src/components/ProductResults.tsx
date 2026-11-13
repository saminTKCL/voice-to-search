import type { ProductCard as ProductCardType } from "@/lib/types";
import { ProductCard } from "./ProductCard";

type Props = {
  products: ProductCardType[];
  productIds: string[];
  emptyMessage: string;
  onNewSession: () => void;
};

export function ProductResults({
  products,
  productIds,
  emptyMessage,
  onNewSession,
}: Props) {
  const hasResults = products.length > 0 || productIds.length > 0;

  return (
    <section className="ids-panel" aria-live="polite">
      <div className="ids-head">
        <h2 className="ids-title">Recommended Products</h2>
        <button type="button" className="ghost" onClick={onNewSession}>
          New session
        </button>
      </div>

      {!hasResults ? (
        <p className="ids-empty">{emptyMessage}</p>
      ) : products.length ? (
        <div className="cards-grid">
          {products.map((item) => (
            <ProductCard
              key={item.productId || Math.random()}
              item={item}
            />
          ))}
        </div>
      ) : (
        <ul className="id-list">
          {productIds.map((id) => (
            <li key={id}>{id}</li>
          ))}
        </ul>
      )}
    </section>
  );
}
