import React, { useState } from 'react';
import { Upload, Loader, Download, Clock, Shield } from 'lucide-react';
import axios from 'axios';

const API_BASE_URL = 'http://localhost:5000';

function SurveillanceCaptionTab() {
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
    formData.append('video', selectedFile);

    try {
      const response = await axios.post(`${API_BASE_URL}/surveillance-caption`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      setResult(response.data);
    } catch (error) {
      console.error('Error:', error);
      alert('Error generating captions: ' + (error.response?.data?.error || error.message));
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadSRT = () => {
    if (!result || !result.srt_file) return;
    
    window.open(`${API_BASE_URL}/download/${result.srt_file}`, '_blank');
  };

  const formatTime = (seconds) => {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  };

  return (
    <div className="bg-white rounded-lg shadow-md border border-slate-200 p-6">
      <h2 className="text-2xl font-bold text-slate-900 mb-4 flex items-center">
        <Shield className="w-6 h-6 mr-2 text-primary" />
        Surveillance Video Captioning with Scene Detection
      </h2>
      
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Upload Section */}
        <div>
          <div className="border-2 border-dashed border-slate-300 rounded-lg p-8 text-center hover:border-primary transition-colors">
            <input
              type="file"
              accept="video/*"
              onChange={handleFileSelect}
              className="hidden"
              id="surveillance-upload"
            />
            <label htmlFor="surveillance-upload" className="cursor-pointer">
              {previewUrl ? (
                <video src={previewUrl} controls className="max-h-64 mx-auto rounded-lg shadow-sm" />
              ) : (
                <div className="py-12">
                  <Upload className="w-16 h-16 mx-auto text-slate-400 mb-4" />
                  <p className="text-slate-600 font-medium">Click to upload surveillance video</p>
                  <p className="text-sm text-slate-400 mt-2">MP4, AVI, MOV up to 100MB</p>
                </div>
              )}
            </label>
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
                Analyzing Video...
              </>
            ) : (
              'Analyze Video'
            )}
          </button>

          {/* Download SRT Button */}
          {result && result.srt_file && (
            <button
              onClick={handleDownloadSRT}
              className="w-full mt-2 bg-green-600 text-white px-6 py-3 rounded-lg font-medium
                       hover:bg-green-700 transition-colors flex items-center justify-center"
            >
              <Download className="w-5 h-5 mr-2" />
              Download SRT File
            </button>
          )}
        </div>

        {/* Results Section */}
        <div>
          {result && (
            <div className="space-y-4">
              {/* Summary */}
              <div className="bg-amber-50 border border-amber-200 rounded-lg p-4">
                <h3 className="text-sm font-semibold text-amber-900 mb-2">Detection Summary</h3>
                <p className="text-slate-800">
                  Detected <span className="font-bold text-amber-700">{result.num_events}</span> events/scenes
                </p>
              </div>

              {/* Timeline */}
              <div>
                <h3 className="text-sm font-semibold text-slate-700 mb-3 flex items-center">
                  <Clock className="w-4 h-4 mr-2" />
                  Event Timeline
                </h3>
                <div className="space-y-3 max-h-96 overflow-y-auto">
                  {result.events.map((event, idx) => (
                    <div key={idx} className="bg-slate-50 border border-slate-200 rounded-lg p-4">
                      <div className="flex items-start justify-between mb-2">
                        <span className="inline-block px-2 py-1 bg-primary text-white text-xs font-medium rounded">
                          Event {event.event_id}
                        </span>
                        <span className="text-xs text-slate-500 font-mono">
                          {formatTime(event.start_time)} - {formatTime(event.end_time)}
                        </span>
                      </div>
                      <p className="text-slate-800 text-sm">{event.caption}</p>
                      <div className="mt-2 text-xs text-slate-500">
                        Duration: {event.duration.toFixed(2)}s
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Metadata */}
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <div className="grid grid-cols-2 gap-2 text-xs text-slate-600">
                  <p>Total Events: <span className="font-semibold">{result.num_events}</span></p>
                  <p>Processing Time: <span className="font-semibold">{result.inference_time.toFixed(3)}s</span></p>
                  <p className="col-span-2">Device: <span className="font-semibold">{result.device}</span></p>
                </div>
              </div>
            </div>
          )}

          {!result && !loading && (
            <div className="h-full flex items-center justify-center text-slate-400">
              <p>Upload a surveillance video to analyze events</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default SurveillanceCaptionTab;
