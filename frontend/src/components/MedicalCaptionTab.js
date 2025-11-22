import React, { useState } from 'react';
import { Upload, Loader, Volume2, Activity, TrendingUp } from 'lucide-react';
import axios from 'axios';

const API_BASE_URL = 'http://localhost:5000';

function MedicalCaptionTab() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  const handleFileSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResult(null);
    }
  };

  const handleSubmit = async () => {
    if (!selectedFile) return;

    setLoading(true);
    const formData = new FormData();
    formData.append('image', selectedFile);

    try {
      const response = await axios.post(`${API_BASE_URL}/medical-caption`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      setResult(response.data);
    } catch (error) {
      console.error('Error:', error);
      alert('Error retrieving captions: ' + (error.response?.data?.error || error.message));
    } finally {
      setLoading(false);
    }
  };

  const handlePlayCaption = async (text) => {
    try {
      const response = await axios.post(`${API_BASE_URL}/tts`, 
        { text },
        { responseType: 'blob' }
      );
      
      const audioUrl = URL.createObjectURL(response.data);
      const audio = new Audio(audioUrl);
      audio.play();
    } catch (error) {
      console.error('Error playing audio:', error);
      alert('Error playing caption');
    }
  };

  const getConfidenceColor = (confidence) => {
    if (confidence >= 80) return 'text-green-600 bg-green-50 border-green-200';
    if (confidence >= 60) return 'text-yellow-600 bg-yellow-50 border-yellow-200';
    return 'text-orange-600 bg-orange-50 border-orange-200';
  };

  return (
    <div className="bg-white rounded-lg shadow-md border border-slate-200 p-6">
      <h2 className="text-2xl font-bold text-slate-900 mb-4 flex items-center">
        <Activity className="w-6 h-6 mr-2 text-primary" />
        Medical Image Captioning with MedCLIP + FAISS
      </h2>
      
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Upload Section */}
        <div>
          <div className="border-2 border-dashed border-slate-300 rounded-lg p-8 text-center hover:border-primary transition-colors">
            <input
              type="file"
              accept="image/*"
              onChange={handleFileSelect}
              className="hidden"
              id="medical-upload"
            />
            <label htmlFor="medical-upload" className="cursor-pointer">
              {previewUrl ? (
                <img src={previewUrl} alt="Preview" className="max-h-64 mx-auto rounded-lg shadow-sm" />
              ) : (
                <div className="py-12">
                  <Upload className="w-16 h-16 mx-auto text-slate-400 mb-4" />
                  <p className="text-slate-600 font-medium">Click to upload X-ray image</p>
                  <p className="text-sm text-slate-400 mt-2">PNG, JPG, JPEG, DICOM</p>
                </div>
              )}
            </label>
          </div>

          {/* Info Box */}
          <div className="mt-4 bg-blue-50 border border-blue-200 rounded-lg p-4">
            <h3 className="text-sm font-semibold text-blue-900 mb-2">How it works</h3>
            <p className="text-xs text-blue-800">
              This module uses embedding-based retrieval to find the most similar radiology 
              report sentences from a corpus of medical findings. Results are ranked by 
              similarity score.
            </p>
          </div>

          {/* Generate Button */}
          <button
            onClick={handleSubmit}
            disabled={!selectedFile || loading}
            className="w-full mt-4 bg-primary text-white px-6 py-3 rounded-lg font-medium
                     hover:bg-blue-700 disabled:bg-slate-300 disabled:cursor-not-allowed
                     transition-colors flex items-center justify-center"
          >
            {loading ? (
              <>
                <Loader className="w-5 h-5 mr-2 animate-spin" />
                Retrieving Captions...
              </>
            ) : (
              'Retrieve Captions'
            )}
          </button>
        </div>

        {/* Results Section */}
        <div>
          {result && (
            <div className="space-y-4">
              {/* Summary */}
              <div className="bg-teal-50 border border-teal-200 rounded-lg p-4">
                <h3 className="text-sm font-semibold text-teal-900 mb-2 flex items-center">
                  <TrendingUp className="w-4 h-4 mr-2" />
                  Top {result.num_retrieved} Retrieved Findings
                </h3>
              </div>

              {/* Retrieved Captions */}
              <div className="space-y-3 max-h-96 overflow-y-auto">
                {result.captions.map((item, idx) => (
                  <div 
                    key={idx} 
                    className={`border rounded-lg p-4 ${getConfidenceColor(item.confidence)}`}
                  >
                    <div className="flex items-start justify-between mb-2">
                      <div className="flex items-center space-x-2">
                        <span className="inline-block px-2 py-1 bg-white text-slate-700 text-xs font-bold rounded">
                          #{item.rank}
                        </span>
                        <span className="text-xs font-semibold">
                          {item.confidence.toFixed(1)}% match
                        </span>
                      </div>
                      <button
                        onClick={() => handlePlayCaption(item.caption)}
                        className="p-2 hover:bg-white rounded-lg transition-colors"
                      >
                        <Volume2 className="w-4 h-4" />
                      </button>
                    </div>
                    <p className="text-sm font-medium">{item.caption}</p>
                    <div className="mt-2">
                      <div className="w-full bg-white rounded-full h-1.5">
                        <div 
                          className="bg-current h-1.5 rounded-full transition-all"
                          style={{ width: `${item.confidence}%` }}
                        />
                      </div>
                    </div>
                  </div>
                ))}
              </div>

              {/* Metadata */}
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <div className="grid grid-cols-2 gap-2 text-xs text-slate-600">
                  <p>Retrieved: <span className="font-semibold">{result.num_retrieved}</span></p>
                  <p>Inference Time: <span className="font-semibold">{result.inference_time.toFixed(3)}s</span></p>
                  <p className="col-span-2">Device: <span className="font-semibold">{result.device}</span></p>
                </div>
              </div>

              {/* Disclaimer */}
              <div className="bg-red-50 border border-red-200 rounded-lg p-3">
                <p className="text-xs text-red-800 font-medium">
                  ⚠️ For research purposes only. Not for clinical diagnosis.
                </p>
              </div>
            </div>
          )}

          {!result && !loading && (
            <div className="h-full flex items-center justify-center text-slate-400">
              <p>Upload a medical image to retrieve similar findings</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default MedicalCaptionTab;
