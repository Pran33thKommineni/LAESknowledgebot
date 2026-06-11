import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { fetchEquipmentDetail, type EquipmentDetail as EquipmentDetailType } from "../api";

export function EquipmentDetail() {
  const { id } = useParams<{ id: string }>();
  const [equipment, setEquipment] = useState<EquipmentDetailType | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!id) return;
    setLoading(true);
    setError(null);
    fetchEquipmentDetail(id)
      .then(setEquipment)
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : "Failed to load equipment");
        setEquipment(null);
      })
      .finally(() => setLoading(false));
  }, [id]);

  if (loading) {
    return (
      <main className="equipment-layout">
        <p className="equipment-status">Loading equipment…</p>
      </main>
    );
  }

  if (error || !equipment) {
    return (
      <main className="equipment-layout">
        <Link to="/equipment" className="back-link">
          ← Back to equipment
        </Link>
        <p className="error-text equipment-status">{error ?? "Equipment not found"}</p>
      </main>
    );
  }

  return (
    <main className="equipment-layout">
      <Link to="/equipment" className="back-link">
        ← Back to equipment
      </Link>

      <section className="equipment-detail">
        <div className="equipment-detail-header">
          <h2>{equipment.name}</h2>
          <span className="doc-count">
            {equipment.productCount} product line{equipment.productCount === 1 ? "" : "s"}
          </span>
        </div>
        <p className="equipment-detail-desc">{equipment.description}</p>

        <div className="equipment-section">
          <h3>Ask LAES-KB (uses AI when you ask)</h3>
          <ul className="suggestion-list">
            {equipment.sampleQuestions.map((q) => (
              <li key={q}>
                <Link to={`/?q=${encodeURIComponent(q)}`} className="suggestion-btn suggestion-link">
                  {q}
                </Link>
              </li>
            ))}
          </ul>
        </div>

        <div className="equipment-section">
          <h3>Product lines ({equipment.products.length})</h3>
          {equipment.products.length === 0 ? (
            <p className="equipment-empty">No products in this category.</p>
          ) : (
            <ol className="equipment-doc-list product-catalog-list">
              {equipment.products.map((product) => (
                <li key={product.productId}>
                  <Link to={`/equipment/product/${product.productId}`} className="product-catalog-link">
                    <div className="source-name">
                      {product.productName}
                      {product.hasManual ? (
                        <span className="manual-badge">Manual</span>
                      ) : (
                        <span className="manual-badge missing">Metadata only</span>
                      )}
                    </div>
                    <div className="source-path">
                      {product.brand} {product.model} · {product.unitCount} asset
                      {product.unitCount === 1 ? "" : "s"}
                      {product.chunkCount > 1 ? ` · ${product.chunkCount} sections` : ""}
                    </div>
                    {product.preview && <p className="product-preview">{product.preview}</p>}
                  </Link>
                </li>
              ))}
            </ol>
          )}
        </div>
      </section>
    </main>
  );
}
