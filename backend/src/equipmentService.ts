import {
  getCatalogCategory,
  getCatalogStats,
  listCatalogCategories,
  type CatalogCategoryDetail,
  type CatalogCategorySummary,
} from "./equipmentKnowledgeService";

export type EquipmentSummary = CatalogCategorySummary;
export type EquipmentDetail = CatalogCategoryDetail;

export function listEquipment(): EquipmentSummary[] {
  return listCatalogCategories();
}

export function getEquipmentById(id: string): EquipmentDetail | null {
  return getCatalogCategory(id);
}

export function getEquipmentStats() {
  return getCatalogStats();
}
