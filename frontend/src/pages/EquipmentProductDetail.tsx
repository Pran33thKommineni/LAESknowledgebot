import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { fetchCatalogProduct, type CatalogProductDetail } from "../api";

function textSourceLabel(source: string): string {
  if (source.startsWith("manual_pdf")) return "PDF manual";
  if (source.startsWith("manual_html")) return "Web manual";
  if (source.includes("curated_reference")) return "Curated reference";
  return "Inventory metadata";
}

export function EquipmentProductDetail() {
  const { productId } = useParams<{ productId: string }>();
  const [product, setProduct] = useState<CatalogProductDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [expandedSection, setExpandedSection] = useState<number | null>(0);

  useEffect(() => {
    if (!productId) return;
    setLoading(true);
    setError(null);
    fetchCatalogProduct(productId)
      .then(setProduct)
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : "Failed to load product");
        setProduct(null);
      })
      .finally(() => setLoading(false));
  }, [productId]);

  if (loading) {
    return (
      <main className="equipment-layout">
        <p className="equipment-status">Loading product…</p>
      </main>
    );
  }

  if (error || !product) {
    return (
      <main className="equipment-layout">
        <Link to="/equipment" className="back-link">
          ← Back to equipment
        </Link>
        <p className="error-text equipment-status">{error ?? "Product not found"}</p>
      </main>
    );
  }

  return (
    <main className="equipment-layout">
      <Link to={`/equipment/${product.categorySlug}`} className="back-link">
        ← Back to {product.category}
      </Link>

      <section className="equipment-detail">
        <div className="equipment-detail-header">
          <h2>{product.productName}</h2>
          <span className="doc-count">{textSourceLabel(product.textSource)}</span>
        </div>

        <div className="product-meta-panel">
          <p>
            <strong>Brand / model:</strong> {product.brand} · {product.model}
          </p>
          <p>
            <strong>Inventory:</strong> {product.unitCount} unit{product.unitCount === 1 ? "" : "s"} · Asset tag
            {product.assetTagIds.length === 1 ? "" : "s"}: {product.assetTagIds.join(", ")}
          </p>
          <p>
            <strong>Status:</strong> {product.statuses.join(", ")}
          </p>
          {product.manualUrl && (
            <p>
              <strong>Official support:</strong>{" "}
              <a href={product.manualUrl} target="_blank" rel="noreferrer">
                {product.manualUrl}
              </a>
            </p>
          )}
        </div>

        <div className="equipment-section">
          <h3>Ask LAES-KB about this item</h3>
          <ul className="suggestion-list">
            {product.sampleQuestions.map((q) => (
              <li key={q}>
                <Link to={`/?q=${encodeURIComponent(q)}`} className="suggestion-btn suggestion-link">
                  {q}
                </Link>
              </li>
            ))}
          </ul>
        </div>

        <div className="equipment-section">
          <h3>
            Manual & reference ({product.sections.length} section
            {product.sections.length === 1 ? "" : "s"})
          </h3>
          <p className="equipment-empty manual-note">
            Served directly from the equipment knowledge base — no AI tokens used to display this page.
          </p>
          <div className="manual-sections">
            {product.sections.map((section) => {
              const isOpen = expandedSection === section.index;
              return (
                <div key={section.index} className="manual-section">
                  <button
                    type="button"
                    className="manual-section-toggle"
                    onClick={() => setExpandedSection(isOpen ? null : section.index)}
                    aria-expanded={isOpen}
                  >
                    Section {section.index + 1} of {section.total}
                  </button>
                  {isOpen && <pre className="manual-section-text">{section.text}</pre>}
                </div>
              );
            })}
          </div>
        </div>
      </section>
    </main>
  );
}
