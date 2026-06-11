import { NavLink, Outlet } from "react-router-dom";

export function Layout() {
  return (
    <div className="app-root">
      <header className="app-header">
        <div className="header-content">
          <div>
            <h1>Expressive Technology Studios (ETS)</h1>
            <p className="subtitle">
              Knowledge base for procedures, equipment, editing bays, and studio docs.
            </p>
          </div>
          <nav className="app-nav" aria-label="Main navigation">
            <NavLink to="/" end className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}>
              Ask LAES-KB
            </NavLink>
            <NavLink
              to="/equipment"
              className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}
            >
              Equipment
            </NavLink>
            <NavLink
              to="/usage"
              className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}
            >
              Usage
            </NavLink>
          </nav>
        </div>
      </header>

      <Outlet />
    </div>
  );
}
