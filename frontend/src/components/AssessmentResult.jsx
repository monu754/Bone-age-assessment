import React from 'react';
import { CheckCircle2, AlertCircle, Sparkles } from 'lucide-react';

const AssessmentResult = ({ assessment, statusInfo, formatMonthsToYears, projectData }) => {
  return (
    <div className="glass-panel results-section">
      <div className="results-header">
        <div>
          <h4>Inference Results</h4>
          <p>{assessment?.uploaded_filename || "Awaiting execution"}</p>
        </div>
        <div className={`status-badge status-${statusInfo.type}`}>
          {statusInfo.type === 'success' ? <CheckCircle2 size={14} /> : <AlertCircle size={14} />}
          {statusInfo.text}
        </div>
      </div>

      {!assessment ? (
        <div className="empty-state">
          <Sparkles size={32} />
          <h5>Ready for Analysis</h5>
          <p>Results will appear here automatically once the inference pipeline completes.</p>
        </div>
      ) : (
        <>
          <div className="result-grid main">
            <div className="result-card primary">
              <span className="label">Estimated Bone Age</span>
              <span className="value blue">
                {formatMonthsToYears(assessment.assessed_boneage_months)}
              </span>
            </div>
            <div className="result-card primary">
              <span className="label">Predicted Sex</span>
              <span className="value purple">
                {assessment.assessed_sex}
              </span>
            </div>
          </div>

          {assessment.actual_comparison?.found && (
            <div className="ground-truth-section">
              <div className="divider">Ground Truth Comparison</div>
              <div className="result-grid secondary">
                <div className="result-card success">
                  <span className="label">Actual Bone Age</span>
                  <span className="value">
                    {formatMonthsToYears(assessment.actual_comparison.actual_boneage_months)}
                  </span>
                </div>
                <div className="result-card warning">
                  <span className="label">Prediction Error</span>
                  <span className="value">
                    {formatMonthsToYears(assessment.actual_comparison.absolute_error_months)}
                  </span>
                </div>
              </div>
            </div>
          )}

          {assessment.actual_comparison?.record_found && !assessment.actual_comparison?.found && (
            <div className="ground-truth-section">
              <div className="divider">Annotation Data</div>
              <div className="result-card secondary">
                <span className="label">Ground Truth Status</span>
                <span className="value">Bone age unavailable</span>
                <p>{assessment.actual_comparison.message}</p>
                {assessment.actual_comparison.actual_sex && (
                  <p>Annotation sex: {assessment.actual_comparison.actual_sex}</p>
                )}
              </div>
            </div>
          )}

          <div className="metrics-detail-grid">
            <div className="detail-item">
              <span className="label">Network Confidence</span>
              <span className="value">{assessment.assessment_confidence_percent.toFixed(1)}%</span>
            </div>
            <div className="detail-item">
              <span className="label">Male Probability</span>
              <span className="value">{(assessment.assessed_sex_probability_male * 100).toFixed(1)}%</span>
            </div>
            <div className="detail-item">
              <span className="label">Inference Model</span>
              <span className="value truncate">{assessment.model_path.split(/[\\/]/).pop()}</span>
            </div>
            <div className="detail-item">
              <span className="label">Benchmark MAE</span>
              <span className="value">{projectData.performance.validationMaeMonths} mo</span>
            </div>
          </div>

          {assessment.gradcam?.overlay_url && (
            <section className="gradcam-section" aria-label="Grad-CAM explanation">
              <div className="divider">Model Attention (Grad-CAM)</div>
              <div className="gradcam-flow">
                <figure className="gradcam-image-card">
                  <img src={assessment.gradcam.original_url} alt="Original X-ray used for assessment" />
                  <figcaption>Original Image</figcaption>
                </figure>
                <div className="gradcam-arrow" aria-hidden="true">
                  <span>↓</span>
                  <small>Prediction shown above</small>
                  <span>↓</span>
                </div>
                <figure className="gradcam-image-card">
                  <img src={assessment.gradcam.overlay_url} alt="Grad-CAM heatmap overlaid on the X-ray" />
                  <figcaption>Grad-CAM Heatmap</figcaption>
                </figure>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
};

export default AssessmentResult;
