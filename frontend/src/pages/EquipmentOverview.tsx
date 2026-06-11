import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { fetchEquipmentList, fetchEquipmentStats, type EquipmentStats, type EquipmentSummary } from "../api";

export function EquipmentOverview() {
  const [equipment, setEquipment] = useState<EquipmentSummary[]>([]);
  const [stats, setStats] = useState<EquipmentStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([fetchEquipmentList(), fetchEquipmentStats()])
      .then(([list, s]) => {
        setEquipment(list);
        setStats(s);
      })
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : "Failed to load equipment");
      })
      .finally(() => setLoading(false));
  }, []);

  return (
    <main className="equipment-layout">
      <section className="equipment-intro">
        <h2>Equipment Overview</h2>
        <p>
          Browse ETS gear from the scraped equipment knowledge base
          {stats
            ? ` — ${stats.assetCount} assets across ${stats.productCount} product lines (${stats.manualCount} with full manuals).`
            : "."}
        </p>
      </section>

      {loading && <p className="equipment-status">Loading equipment…</p>}
      {error && <p className="error-text equipment-status">{error}</p>}

      {!loading && !error && (
        <section className="equipment-grid" aria-label="Equipment categories">
          {equipment.map((item) => (
            <Link key={item.id} to={`/equipment/${item.id}`} className="equipment-card">
              <div className="equipment-card-header">
                <h3>{item.name}</h3>
                <span className="doc-count">
                  {item.productCount} product{item.productCount === 1 ? "" : "s"}
                </span>
              </div>
              <p className="equipment-card-desc">{item.description}</p>
              <div className="equipment-card-meta">
                <span>{item.assetCount} asset{item.assetCount === 1 ? "" : "s"}</span>
                <span>{item.manualCount} manual{item.manualCount === 1 ? "" : "s"}</span>
              </div>
            </Link>
          ))}
        </section>
      )}
    </main>
  );
}
