import { useEffect, useMemo, useState } from "react";
import { projectData } from "./data/projectData";
import { 
  Activity, 
  BarChart3, 
  Database,
  Layers,
  Search,
  Bell,
  User
} from "lucide-react";

// Components
import Sidebar from "./components/Sidebar";
import MetricCard from "./components/MetricCard";
import UploadSection from "./components/UploadSection";
import AssessmentResult from "./components/AssessmentResult";
import AnatomyPanel from "./components/AnatomyPanel";

// Utils
function formatMonthsToYears(totalMonths) {
  const months = Math.round(totalMonths);
  const years = Math.floor(months / 12);
  const remaining = months % 12;
  if (years === 0) return `${remaining} month${remaining !== 1 ? 's' : ''}`;
  if (remaining === 0) return `${years} year${years !== 1 ? 's' : ''}`;
  return `${years} year${years !== 1 ? 's' : ''} ${remaining} month${remaining !== 1 ? 's' : ''}`;
}

function formatAssessmentStatus(assessment) {
  if (!assessment) return { text: "Waiting for inference", type: "waiting" };
  if (assessment.actual_comparison?.found) return { text: "Compared to ground truth", type: "success" };
  if (assessment.actual_comparison?.record_found) return { text: "Annotation has no bone-age label", type: "waiting" };
  return { text: "Live model response", type: "success" };
}

const SUPPORTED_IMAGE_TYPES = new Set(["image/png", "image/jpeg"]);
const SUPPORTED_IMAGE_EXTENSIONS = /\.(png|jpe?g)$/i;

function App() {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [isAssessing, setIsAssessing] = useState(false);
  const [assessment, setAssessment] = useState(null);
  const [errorMessage, setErrorMessage] = useState("");
  const [apiStatus, setApiStatus] = useState("Booting...");
  const [historyItems, setHistoryItems] = useState([]);
  const [dashboardData, setDashboardData] = useState(null);

  // Sync preview URL with selected file
  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl("");
      return undefined;
    }
    const objectUrl = URL.createObjectURL(selectedFile);
    setPreviewUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [selectedFile]);

  // Health check
  useEffect(() => {
    let cancelled = false;
    let timerId;

    async function checkHealth() {
      try {
        const response = await fetch("/api/health");
        if (!response.ok) throw new Error();
        if (!cancelled) setApiStatus("Live");
      } catch (_error) {
        if (!cancelled) {
          setApiStatus("Connecting...");
          timerId = window.setTimeout(checkHealth, 2000);
        }
      }
    }

    checkHealth();
    return () => {
      cancelled = true;
      if (timerId) window.clearTimeout(timerId);
    };
  }, []);

  // Fetch Dashboard Metrics
  useEffect(() => {
    async function fetchDashboard() {
      try {
        const response = await fetch("/api/dashboard");
        if (response.ok) {
          const data = await response.json();
          setDashboardData(data.dashboard);
        }
      } catch (err) {
        console.error("Failed to fetch dashboard data:", err);
      }
    }
    fetchDashboard();
  }, []);

  // Fetch History
  useEffect(() => {
    if (activeTab !== 'history') return;
    
    async function fetchHistory() {
      try {
        const response = await fetch("/api/history");
        if (response.ok) {
          const data = await response.json();
          setHistoryItems(data.history || []);
        }
      } catch (err) {
        console.error("Failed to fetch history:", err);
      }
    }
    fetchHistory();
  }, [activeTab]);

  const metricCards = useMemo(() => {
    const mae = dashboardData?.latest_evaluation?.metrics?.val_mae || projectData.performance.validationMaeMonths;
    const rmse = dashboardData?.latest_evaluation?.metrics?.val_rmse || projectData.performance.validationRmseMonths;
    const sexAuc = dashboardData?.latest_evaluation?.metrics?.val_sex_auc || projectData.performance.sexAuc;
    const totalStudies = dashboardData?.total_labeled_studies || projectData.totalLabeledStudies || 12611;

    return [
      {
        label: "Validation MAE",
        value: `${typeof mae === 'number' ? mae.toFixed(2) : mae} mo`,
        detail: "Current production checkpoint",
        icon: Activity,
        trend: -2.4
      },
      {
        label: "Validation RMSE",
        value: `${typeof rmse === 'number' ? rmse.toFixed(2) : rmse} mo`,
        detail: "Spread across labeled studies",
        icon: BarChart3,
        trend: -1.8
      },
      {
        label: "Sex AUC",
        value: typeof sexAuc === 'number' ? sexAuc.toFixed(3) : sexAuc,
        detail: "Auxiliary clinical signal",
        icon: Layers,
        trend: 0.5
      },
      {
        label: "Labeled Studies",
        value: totalStudies.toLocaleString(),
        detail: "Total training & validation",
        icon: Database,
      },
    ];
  }, [dashboardData]);

  const quickInsights = useMemo(() => {
    if (dashboardData) {
      const trainDate = dashboardData.latest_training?.created_at;
      const dateStr = trainDate ? new Date(trainDate).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' }) : new Date().toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
      const chk = dashboardData.latest_evaluation?.model_path?.split(/[\\/]/)?.pop() || "v2.5.1-medical";
      const acc = dashboardData.latest_evaluation?.metrics?.val_sex_accuracy;
      const accStr = acc !== undefined ? `${(acc * 100).toFixed(1)}%` : `${projectData.performance.sexAccuracy}%`;

      return [
        { label: "Latest Checkpoint", value: chk },
        { label: "Fine-tune Date", value: dateStr },
        { label: "Sex Accuracy", value: accStr },
      ];
    }
    return projectData.quickInsights;
  }, [dashboardData]);

  async function handleAssess() {
    if (!selectedFile) {
      setErrorMessage("Please select an X-ray image first.");
      return;
    }

    setIsAssessing(true);
    setErrorMessage("");

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      formData.append("compareActual", "true");

      const response = await fetch("/api/assess", {
        method: "POST",
        body: formData,
      });

      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || "Assessment failed.");
      
      setAssessment(payload);
      setHistoryItems(prev => [payload, ...prev]);
    } catch (error) {
      setAssessment(null);
      setErrorMessage(error.message || "The inference service did not return a result.");
    } finally {
      setIsAssessing(false);
    }
  }

  function handleFileChange(file) {
    if (!file) {
      setSelectedFile(null);
      return;
    }

    const isSupported = SUPPORTED_IMAGE_TYPES.has(file.type)
      || SUPPORTED_IMAGE_EXTENSIONS.test(file.name);
    if (!isSupported) {
      setSelectedFile(null);
      setErrorMessage("Please select a PNG, JPG, or JPEG image.");
      return;
    }

    setErrorMessage("");
    setSelectedFile(file);
  }

  const statusInfo = formatAssessmentStatus(assessment);

  return (
    <div className="app-shell">
      <div className="ambient-background">
        <div className="orb orb-1"></div>
        <div className="orb orb-2"></div>
      </div>

      <Sidebar activeTab={activeTab} setActiveTab={setActiveTab} />

      <main className="main-content fade-in">
        {/* Top Header */}
        <header className="content-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '2.5rem' }}>
          <div>
            <h2 style={{ fontSize: '1.75rem', marginBottom: '0.25rem' }}>
              {activeTab === 'dashboard' ? 'Clinical Overview' : 
               activeTab === 'workspace' ? 'Assessment Workspace' : 
               activeTab === 'history' ? 'Assessment History' : 'Intelligence Insights'}
            </h2>
            <p style={{ color: 'var(--text-dim)', fontSize: '0.9rem' }}>
              System Status: <span style={{ color: apiStatus === 'Live' ? 'var(--success)' : 'var(--warning)', fontWeight: 600 }}>{apiStatus}</span>
            </p>
          </div>
          
          <div className="header-actions" style={{ display: 'flex', gap: '1rem', alignItems: 'center' }}>
            <div className="search-bar" style={{ position: 'relative' }}>
              <Search size={18} style={{ position: 'absolute', left: '12px', top: '50%', transform: 'translateY(-50%)', color: 'var(--text-dim)' }} />
              <input type="text" placeholder="Search studies..." style={{ padding: '0.6rem 1rem 0.6rem 2.5rem', background: 'var(--bg-surface)', border: '1px solid var(--border)', borderRadius: '10px', color: 'var(--text-main)', width: '240px' }} />
            </div>
            <button className="icon-btn" style={{ padding: '0.6rem', background: 'var(--bg-surface)', border: '1px solid var(--border)', borderRadius: '10px', color: 'var(--text-muted)' }}>
              <Bell size={20} />
            </button>
            <div className="user-profile" style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', padding: '0.4rem 1rem 0.4rem 0.4rem', background: 'var(--bg-surface)', borderRadius: '99px', border: '1px solid var(--border)' }}>
              <div style={{ width: '32px', height: '32px', borderRadius: '50%', background: 'var(--secondary)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                <User size={18} color="white" />
              </div>
              <span style={{ fontSize: '0.85rem', fontWeight: 500 }}>Dr. Clinical</span>
            </div>
          </div>
        </header>

        {activeTab === 'dashboard' && (
          <div className="dashboard-view">
            <div className="metrics-grid">
              {metricCards.map((card, idx) => (
                <MetricCard key={idx} {...card} />
              ))}
            </div>
            
            <div className="bento-layout">
              <div className="span-8">
                <AnatomyPanel />
              </div>
              <div className="span-4">
                <div className="glass-panel" style={{ height: '100%' }}>
                  <h4>Quick Insights</h4>
                  <div style={{ marginTop: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
                    {quickInsights?.map((item, i) => (
                      <div key={i} className="insight-item fade-in" style={{ animationDelay: `${i * 0.1}s` }}>
                        <div style={{ fontSize: '0.8rem', color: 'var(--text-dim)', marginBottom: '0.25rem' }}>{item.label}</div>
                        <div style={{ fontSize: '1rem', fontWeight: 600 }}>{item.value}</div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {activeTab === 'workspace' && (
          <div className="bento-layout">
            <div className="span-4">
              <UploadSection 
                selectedFile={selectedFile}
                onFileChange={handleFileChange}
                previewUrl={previewUrl}
                onAssess={handleAssess}
                isAssessing={isAssessing}
                errorMessage={errorMessage}
              />
            </div>
            <div className="span-8">
              <AssessmentResult 
                assessment={assessment}
                statusInfo={statusInfo}
                formatMonthsToYears={formatMonthsToYears}
                projectData={projectData}
              />
            </div>
          </div>
        )}

        {activeTab === 'history' && (
          <div className="glass-panel" style={{ padding: '2rem' }}>
            <h3 style={{ marginBottom: '1.5rem', color: 'var(--primary)' }}>Assessment History</h3>
            {historyItems.length === 0 ? (
              <div style={{ textAlign: 'center', padding: '3rem' }}>
                <Activity size={48} style={{ opacity: 0.2, margin: '0 auto 1.5rem' }} />
                <p style={{ color: 'var(--text-dim)' }}>No historical records found.</p>
              </div>
            ) : (
              <div className="history-list" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                {historyItems.map((item, i) => (
                  <div key={i} className="detail-item fade-in" style={{ animationDelay: `${i * 0.05}s`, display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '1rem', alignItems: 'center' }}>
                    <div>
                      <div className="label">File</div>
                      <div className="value truncate" title={item.uploaded_filename}>{item.uploaded_filename || 'Unknown'}</div>
                    </div>
                    <div>
                      <div className="label">Estimated Age</div>
                      <div className="value blue">{formatMonthsToYears(item.assessed_boneage_months)}</div>
                    </div>
                    <div>
                      <div className="label">Date</div>
                      <div className="value" style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>{new Date(item.created_at).toLocaleString()}</div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {activeTab === 'insights' && (
          <div className="glass-panel" style={{ textAlign: 'center', padding: '5rem' }}>
            <BarChart3 size={48} style={{ opacity: 0.2, marginBottom: '1.5rem' }} />
            <h3>Model Lifecycle</h3>
            <p style={{ color: 'var(--text-dim)' }}>Training logs and evaluation metrics visualization.</p>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
