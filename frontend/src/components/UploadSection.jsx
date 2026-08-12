import React from 'react';
import { UploadCloud, Image as ImageIcon, ChevronRight, AlertCircle } from 'lucide-react';

const UploadSection = ({ selectedFile, onFileChange, previewUrl, onAssess, isAssessing, errorMessage }) => {
  const handleFileChange = (event) => {
    onFileChange(event.target.files?.[0] ?? null);
    // Permit selecting the same file again after an error or completed assessment.
    event.target.value = '';
  };

  return (
    <div className="glass-panel upload-section">
      <div className="section-title">
        <h4>Input Source</h4>
        <p>Select a DICOM-derived JPEG/PNG</p>
      </div>

      <label className="upload-area">
        <input
          type="file"
          accept=".png,.jpg,.jpeg,image/png,image/jpeg"
          onChange={handleFileChange}
        />
        <div className="upload-content">
          <div className="upload-icon">
            <UploadCloud size={32} />
          </div>
          <div>
            <h4>{selectedFile ? selectedFile.name : "Drag & Drop Image"}</h4>
            <p>{selectedFile ? "Click to change file" : "or click to browse local files"}</p>
          </div>
        </div>
      </label>

      <button
        type="button"
        className="btn btn-primary full-width"
        onClick={onAssess}
        disabled={isAssessing || !selectedFile}
      >
        {isAssessing ? (
          <>Processing <span className="spinner">⟳</span></>
        ) : (
          <>Run Inference Pipeline <ChevronRight size={18} /></>
        )}
      </button>

      {errorMessage && (
        <div className="error-alert">
          <AlertCircle size={18} />
          <span>{errorMessage}</span>
        </div>
      )}

      <div className={`preview-container ${isAssessing ? 'scanning' : ''}`}>
        {previewUrl ? (
          <img src={previewUrl} alt="Preview" />
        ) : (
          <div className="preview-placeholder">
            <ImageIcon size={48} />
            <span>Awaiting image selection</span>
          </div>
        )}
      </div>
    </div>
  );
};

export default UploadSection;
