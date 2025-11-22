import React, { useState } from 'react';
import { Image, Video, Shield, Activity } from 'lucide-react';
import ImageCaptionTab from './components/ImageCaptionTab';
import VideoCaptionTab from './components/VideoCaptionTab';
import SurveillanceCaptionTab from './components/SurveillanceCaptionTab';
import MedicalCaptionTab from './components/MedicalCaptionTab';

function App() {
  const [activeTab, setActiveTab] = useState('image');

  const tabs = [
    { id: 'image', name: 'Image Captioning', icon: Image },
    { id: 'video', name: 'Video Captioning', icon: Video },
    { id: 'surveillance', name: 'Surveillance', icon: Shield },
    { id: 'medical', name: 'Medical Imaging', icon: Activity }
  ];

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 to-slate-100">
      {/* Header */}
      <header className="bg-white shadow-sm border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          <h1 className="text-3xl font-bold text-slate-900">
            Multi Vision-Language Captioning System
          </h1>
          <p className="mt-2 text-sm text-slate-600">
            Advanced AI-powered captioning for images, videos, surveillance, and medical imaging
          </p>
        </div>
      </header>

      {/* Tab Navigation */}
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-6">
        <div className="bg-white rounded-lg shadow-sm border border-slate-200 p-1">
          <nav className="flex space-x-1" aria-label="Tabs">
            {tabs.map((tab) => {
              const Icon = tab.icon;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`
                    flex-1 flex items-center justify-center px-4 py-3 rounded-md text-sm font-medium
                    transition-all duration-200
                    ${activeTab === tab.id
                      ? 'bg-primary text-white shadow-md'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
                    }
                  `}
                >
                  <Icon className="w-5 h-5 mr-2" />
                  {tab.name}
                </button>
              );
            })}
          </nav>
        </div>

        {/* Tab Content */}
        <div className="mt-6 mb-8">
          {activeTab === 'image' && <ImageCaptionTab />}
          {activeTab === 'video' && <VideoCaptionTab />}
          {activeTab === 'surveillance' && <SurveillanceCaptionTab />}
          {activeTab === 'medical' && <MedicalCaptionTab />}
        </div>
      </div>

      {/* Footer */}
      <footer className="bg-white border-t border-slate-200 mt-12">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          <p className="text-center text-sm text-slate-500">
            Multi Vision-Language Captioning System | Final Year Engineering Project
          </p>
        </div>
      </footer>
    </div>
  );
}

export default App;
