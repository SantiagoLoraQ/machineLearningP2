import React, { useMemo } from 'react';

export default function AnalysisWorkbench({
  title,
  subtitle,
  items = [],
  activeId,
  onSelect,
  children,
}) {
  const groupedItems = useMemo(() => {
    const groups = [];
    const groupMap = new Map();

    for (const item of items) {
      const groupName = item.group || 'Vistas';
      if (!groupMap.has(groupName)) {
        const entry = { name: groupName, items: [] };
        groupMap.set(groupName, entry);
        groups.push(entry);
      }
      groupMap.get(groupName).items.push(item);
    }

    return groups;
  }, [items]);

  return (
    <div className="workbench-layout">
      <aside className="workbench-sidebar" aria-label={`Menú de ${title}`}>
        <div className="workbench-sidebar-header">
          <h2 className="workbench-sidebar-title">{title}</h2>
          {subtitle && <p className="workbench-sidebar-sub">{subtitle}</p>}
        </div>

        <div className="workbench-mobile-bar">
          <select
            className="select workbench-mobile-select"
            value={activeId}
            onChange={(e) => onSelect(e.target.value)}
            aria-label={`Seleccionar vista en ${title}`}
          >
            {groupedItems.map((group) => (
              <optgroup key={group.name} label={group.name}>
                {group.items.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.badge ? `${item.label} (${item.badge})` : item.label}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </div>

        <nav className="workbench-nav" aria-label={`Vistas de ${title}`}>
          {groupedItems.map((group) => (
            <div key={group.name} className="workbench-group">
              <div className="workbench-group-label">{group.name}</div>
              {group.items.map((item) => {
                const Icon = item.icon;
                const isActive = item.id === activeId;
                return (
                  <button
                    key={item.id}
                    type="button"
                    className={`workbench-nav-item ${isActive ? 'active' : ''}`}
                    onClick={() => onSelect(item.id)}
                    aria-current={isActive ? 'page' : undefined}
                  >
                    <span className="workbench-nav-item-main">
                      {Icon && <Icon size={15} className="workbench-nav-icon" />}
                      <span>{item.label}</span>
                    </span>
                    {item.badge !== undefined && item.badge !== null && item.badge !== '' && (
                      <span className="workbench-item-badge">{item.badge}</span>
                    )}
                  </button>
                );
              })}
            </div>
          ))}
        </nav>
      </aside>

      <section className="workbench-canvas" aria-live="polite">
        {children}
      </section>
    </div>
  );
}
