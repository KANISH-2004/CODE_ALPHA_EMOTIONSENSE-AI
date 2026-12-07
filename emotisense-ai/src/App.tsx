import React, { useEffect, useState } from 'react';
import {
  Activity,
  AudioWaveform,
  BarChart3,
  Cpu,
  Database,
  Info,
  LayoutDashboard,
  Menu,
  Mic,
  Upload,
  X,
} from 'lucide-react';
import { AboutPage } from './pages/AboutPage';
import { AnalyticsPage } from './pages/AnalyticsPage';
import { AudioUploadPage } from './pages/AudioUploadPage';
import { DashboardPage } from './pages/DashboardPage';
import { DatasetManagementPage } from './pages/DatasetManagementPage';
import { AppPage, LandingPage } from './pages/LandingPage';
import { LiveDetectionPage } from './pages/LiveDetectionPage';
import { ModelPerformancePage } from './pages/ModelPerformancePage';

interface NavItem {
  id: Exclude<AppPage, 'landing'>;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'live', label: 'Live Detection', icon: Mic },
  { id: 'upload', label: 'Audio Upload', icon: Upload },
  { id: 'analytics', label: 'Emotion Analytics', icon: BarChart3 },
  { id: 'models', label: 'Model Performance', icon: Cpu },
  { id: 'dataset', label: 'Dataset Management', icon: Database },
  { id: 'about', label: 'About Project', icon: Info },
];

const PAGE_LABELS: Record<Exclude<AppPage, 'landing'>, string> = {
  dashboard: 'Overview Dashboard',
  live: 'Live Voice Detection',
  upload: 'Audio Upload',
  analytics: 'Emotion Analytics',
  models: 'Model Performance',
  dataset: 'Dataset Management',
  about: 'About Project',
};

function getInitialPage(): AppPage {
  const params = new URLSearchParams(window.location.search);
  const requested = params.get('page') as AppPage | null;
  if (
    requested &&
    ['landing', 'dashboard', 'live', 'upload', 'analytics', 'models', 'dataset', 'about'].includes(
      requested
    )
  ) {
    return requested;
  }
  if (params.get('autostart') === '1') {
    return 'dashboard';
  }
  return 'landing';
}

export default function App() {
  const [page, setPage] = useState<AppPage>(getInitialPage);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior });
  }, [page]);

  const navigate = (target: AppPage) => {
    setPage(target);
    setMobileMenuOpen(false);
  };

  if (page === 'landing') {
    return <LandingPage onNavigate={navigate} />;
  }

  return (
    <div className="min-h-screen bg-[#070B14] text-slate-100 flex">
      {/* Desktop Sidebar (256px) */}
      <aside className="hidden lg:flex lg:flex-col w-64 shrink-0 border-r border-slate-800/80 bg-[#0A101E] sticky top-0 h-screen">
        <div className="h-16 px-6 flex items-center border-b border-slate-800/80">
          <button
            type="button"
            onClick={() => navigate('landing')}
            className="flex items-center gap-2.5 text-base font-display font-bold tracking-tight text-white cursor-pointer whitespace-nowrap"
          >
            <AudioWaveform className="w-5 h-5 text-indigo-400 shrink-0" aria-hidden="true" />
            <span>EMOTISENSE AI</span>
          </button>
        </div>

        <nav aria-label="Workspace navigation" className="flex-1 p-4 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = page === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => navigate(item.id)}
                aria-current={active ? 'page' : undefined}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium transition-colors cursor-pointer whitespace-nowrap ${
                  active
                    ? 'bg-indigo-600/20 text-white border border-indigo-500/35'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/50 border border-transparent'
                }`}
              >
                <Icon
                  className={`w-4 h-4 shrink-0 ${active ? 'text-indigo-400' : 'text-slate-500'}`}
                />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-800/80 text-xs text-slate-500 leading-relaxed">
          Speech Emotion Recognition · Vocal prosody patterns only
        </div>
      </aside>

      {/* Mobile Drawer Overlay */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/70 backdrop-blur-xs"
            onClick={() => setMobileMenuOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative w-72 max-w-[82vw] bg-[#0A101E] border-r border-slate-800 flex flex-col h-full z-10">
            <div className="h-14 px-5 flex items-center justify-between border-b border-slate-800">
              <button
                type="button"
                onClick={() => navigate('landing')}
                className="flex items-center gap-2 text-base font-display font-bold text-white"
              >
                <AudioWaveform className="w-5 h-5 text-indigo-400" aria-hidden="true" />
                <span>EMOTISENSE AI</span>
              </button>
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                aria-label="Close navigation menu"
                className="p-2 text-slate-400 hover:text-white rounded-lg"
              >
                <X className="w-5 h-5" aria-hidden="true" />
              </button>
            </div>
            <nav aria-label="Mobile workspace navigation" className="flex-1 p-4 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = page === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => navigate(item.id)}
                    aria-current={active ? 'page' : undefined}
                    className={`w-full flex items-center gap-3 px-3.5 py-3 rounded-lg text-sm font-medium transition-colors cursor-pointer ${
                      active
                        ? 'bg-indigo-600/20 text-white border border-indigo-500/35'
                        : 'text-slate-400 hover:text-white hover:bg-slate-800/50 border border-transparent'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Contextual Workspace Header (<= 64px height to stay well under 15% mobile cap) */}
        <header className="sticky top-0 z-30 h-16 px-4 sm:px-6 lg:px-8 border-b border-slate-800/80 bg-[#070B14]/90 backdrop-blur-md flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation menu"
              className="lg:hidden p-2 -ml-2 text-slate-300 hover:text-white rounded-lg hover:bg-slate-800/60 cursor-pointer"
            >
              <Menu className="w-5 h-5" aria-hidden="true" />
            </button>
            <div className="flex items-center gap-2 text-sm text-slate-400 truncate">
              <span className="hidden sm:inline text-slate-500">Workspace</span>
              <span className="hidden sm:inline text-slate-700" aria-hidden="true">
                /
              </span>
              <span className="font-medium text-slate-100 truncate">{PAGE_LABELS[page]}</span>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            {page !== 'upload' && (
              <button
                type="button"
                onClick={() => navigate('upload')}
                className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold text-white bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 transition-all cursor-pointer whitespace-nowrap"
              >
                <Activity className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Analyze Audio</span>
              </button>
            )}
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1320px] w-full mx-auto">
          {page === 'dashboard' && <DashboardPage onNavigate={navigate} />}
          {page === 'live' && <LiveDetectionPage />}
          {page === 'upload' && <AudioUploadPage />}
          {page === 'analytics' && <AnalyticsPage />}
          {page === 'models' && <ModelPerformancePage />}
          {page === 'dataset' && <DatasetManagementPage />}
          {page === 'about' && <AboutPage />}
        </main>
      </div>
    </div>
  );
}
