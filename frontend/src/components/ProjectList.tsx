import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { api } from '../lib/api';
import { navigate } from '../lib/router';
import type { Project } from '../lib/types';
import { Icon, Ring } from './Icons';
import TopNav from './TopNav';

/** Workspace dashboard: totals across all projects, searchable project grid, "New project" dialog. */
export default function ProjectList() {
  const [projects, setProjects] = useState<Project[] | null>(null);
  const [query, setQuery] = useState('');
  const [dialogOpen, setDialogOpen] = useState(false);
  const [name, setName] = useState('');
  const [classes, setClasses] = useState('');
  const [error, setError] = useState<string | null>(null);
  const nameRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    api.listProjects().then(setProjects).catch((e) => setError(String(e.message)));
  }, []);

  useEffect(() => {
    if (!dialogOpen) return;
    nameRef.current?.focus();
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setDialogOpen(false); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [dialogOpen]);

  const totals = useMemo(() => {
    const list = projects ?? [];
    const images = list.reduce((s, p) => s + p.image_count, 0);
    const done = list.reduce((s, p) => s + p.done_count, 0);
    const objects = list.reduce((s, p) => s + p.annotation_count, 0);
    return { projects: list.length, images, done, objects, pct: images ? Math.round((100 * done) / images) : 0 };
  }, [projects]);

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!projects || !q) return projects;
    return projects.filter((p) => p.name.toLowerCase().includes(q) || p.classes.some((c) => c.name.toLowerCase().includes(q)));
  }, [projects, query]);

  const create = async (e: FormEvent) => {
    e.preventDefault();
    const names = classes.split(',').map((c) => c.trim()).filter(Boolean);
    if (!name.trim()) return;
    try {
      const p = await api.createProject(name.trim(), names.map((n) => ({ name: n })));
      navigate(`/projects/${p.id}`);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  return (
    <div className="app-shell">
      <TopNav />
      <main className="page">
        <header className="dash-head">
          <div>
            <h1>Projects</h1>
            <p className="muted">Annotation workspaces with AI assistance. Open one to continue labeling.</p>
          </div>
          <div className="dash-actions">
            <label className="search">
              <Icon name="search" size={16} />
              <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search projects or classes" />
            </label>
            <button className="primary" onClick={() => setDialogOpen(true)}>
              <Icon name="plus" size={16} /> New project
            </button>
          </div>
        </header>

        <section className="stat-row">
          <Kpi icon="layers" label="Projects" value={totals.projects.toLocaleString()} />
          <Kpi icon="image" label="Images" value={totals.images.toLocaleString()} sub={`${totals.done.toLocaleString()} completed`} />
          <Kpi icon="tag" label="Labeled objects" value={totals.objects.toLocaleString()} />
          <div className="stat">
            <Ring value={totals.images ? totals.done / totals.images : 0} size={46} />
            <div>
              <div className="stat-label">Completion</div>
              <div className="stat-value">{totals.pct}%</div>
              <div className="stat-sub">across all projects</div>
            </div>
          </div>
        </section>

        {error && !dialogOpen && <p className="error small">{error}</p>}
        {projects === null && !error && <div className="empty">Loading…</div>}
        {projects?.length === 0 && (
          <div className="empty">
            <Icon name="layers" size={32} />
            <p>No projects yet.</p>
            <button className="primary" onClick={() => setDialogOpen(true)}><Icon name="plus" size={16} /> Create your first project</button>
          </div>
        )}
        {projects && projects.length > 0 && shown?.length === 0 && (
          <div className="empty"><p>No project matches “{query}”.</p></div>
        )}

        <div className="project-grid">
          {shown?.map((p) => (
            <a key={p.id} className="card project-card" href={`#/projects/${p.id}`}>
              <div className="cover">
                {p.cover_image_id != null ? (
                  <img src={api.imageUrl(p.cover_image_id)} alt="" loading="lazy" />
                ) : (
                  <span className="cover-empty"><Icon name="image" size={28} /></span>
                )}
              </div>
              <div className="project-body">
                <div className="project-title">
                  <div>
                    <h3>{p.name}</h3>
                    <div className="class-chips">
                      {p.classes.map((c) => (
                        <span key={c.id} className="chip"><span className="swatch" style={{ background: c.color }} />{c.name}</span>
                      ))}
                    </div>
                  </div>
                  <Ring value={p.image_count ? p.done_count / p.image_count : 0} />
                </div>
                <div className="project-meta muted small">
                  <span><Icon name="image" size={14} /> {p.image_count} images</span>
                  <span><Icon name="check" size={14} /> {p.done_count} done</span>
                  <span><Icon name="tag" size={14} /> {p.annotation_count.toLocaleString()} objects</span>
                </div>
              </div>
            </a>
          ))}
        </div>
      </main>

      {dialogOpen && (
        <div className="modal-backdrop" onMouseDown={() => setDialogOpen(false)}>
          <form className="card modal create-card" onSubmit={create} onMouseDown={(e) => e.stopPropagation()}>
            <div className="row-between">
              <h3>New project</h3>
              <button type="button" className="icon" onClick={() => setDialogOpen(false)} aria-label="Close"><Icon name="x" size={16} /></button>
            </div>
            <label>
              Name
              <input ref={nameRef} value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Street scenes" required />
            </label>
            <label>
              Classes <span className="muted">(comma separated, editable later)</span>
              <input value={classes} onChange={(e) => setClasses(e.target.value)} placeholder="car, person, traffic light" />
            </label>
            <p className="muted small">AI suggestions start right away from these class names, no training needed.</p>
            {error && <p className="error small">{error}</p>}
            <div className="modal-actions">
              <button type="button" onClick={() => setDialogOpen(false)}>Cancel</button>
              <button type="submit" className="primary">Create project</button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}

function Kpi({ icon, label, value, sub }: { icon: string; label: string; value: string; sub?: string }) {
  return (
    <div className="stat">
      <span className="stat-icon"><Icon name={icon} size={20} /></span>
      <div>
        <div className="stat-label">{label}</div>
        <div className="stat-value">{value}</div>
        {sub && <div className="stat-sub">{sub}</div>}
      </div>
    </div>
  );
}
