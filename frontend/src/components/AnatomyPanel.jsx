import React from 'react';
import handAnatomyImg from '../assets/hand_anatomy.jpg';

const AnatomyPanel = () => {
  return (
    <div className="glass-panel anatomy-panel">
      <div className="section-title">
        <h4>Skeletal Anatomy Reference</h4>
        <p>Phalanges, Metacarpal, and Carpal mapping</p>
      </div>
      <div className="anatomy-visual">
        <img 
          src={handAnatomyImg} 
          alt="Hand Anatomy" 
          className="anatomy-image"
        />
        <div className="anatomy-overlay"></div>
      </div>
    </div>
  );
};

export default AnatomyPanel;
