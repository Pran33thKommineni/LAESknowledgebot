import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { ChatPage } from "./pages/ChatPage";
import { EquipmentDetail } from "./pages/EquipmentDetail";
import { EquipmentOverview } from "./pages/EquipmentOverview";
import { EquipmentProductDetail } from "./pages/EquipmentProductDetail";
import { TokenUsagePage } from "./pages/TokenUsagePage";
import "./App.css";

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<ChatPage />} />
          <Route path="equipment" element={<EquipmentOverview />} />
          <Route path="equipment/product/:productId" element={<EquipmentProductDetail />} />
          <Route path="equipment/:id" element={<EquipmentDetail />} />
          <Route path="usage" element={<TokenUsagePage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}

export default App;
