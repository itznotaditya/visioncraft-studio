import React, { useState } from 'react';
import { Upload, Loader, Volume2, Film } from 'lucide-react';
import axios from 'axios';

const API_BASE_URL = 'http://localhost:5000';

function VideoCaptionTab() {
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
      const response = await axios.post(`${API_BASE_URL}/video-caption`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      setResult(response.data);
    } catch (error) {
      console.error('Error:', error);
      alert('Error generating caption: ' + (error.response?.data?.error || error.message));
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

  return (
    <div className="bg-white rounded-lg shadow-md border border-slate-200 p-6">
      <h2 className="text-2xl font-bold text-slate-900 mb-4 flex items-center">
        <Film className="w-6 h-6 mr-2 text-primary" />
        Video Captioning with Vid2Seq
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
              id="video-upload"
            />
            <label htmlFor="video-upload" className="cursor-pointer">
              {previewUrl ? (
                <video src={previewUrl} controls className="max-h-64 mx-auto rounded-lg shadow-sm" />
              ) : (
                <div className="py-12">
                  <Upload className="w-16 h-16 mx-auto text-slate-400 mb-4" />
                  <p className="text-slate-600 font-medium">Click to upload video</p>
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
                Processing Video...
              </>
            ) : (
              'Generate Caption'
            )}
          </button>
        </div>

        {/* Results Section */}
        <div>
          {result && (
            <div className="space-y-4">
              {/* Video Summary */}
              <div className="bg-purple-50 border border-purple-200 rounded-lg p-4">
                <div className="flex items-start justify-between">
                  <div className="flex-1">
                    <h3 className="text-sm font-semibold text-purple-900 mb-2">Video Summary</h3>
                    <p className="text-slate-800 text-lg">{result.caption}</p>
                  </div>
                  <button
                    onClick={() => handlePlayCaption(result.caption)}
                    className="ml-2 p-2 text-purple-600 hover:bg-purple-100 rounded-lg transition-colors"
                  >
                    <Volume2 className="w-5 h-5" />
                  </button>
                </div>
              </div>

              {/* Frame Captions */}
              {result.frame_captions && result.frame_captions.length > 0 && (
                <div>
                  <h3 className="text-sm font-semibold text-slate-700 mb-3">Sample Frame Captions</h3>
                  <div className="space-y-2">
                    {result.frame_captions.map((caption, idx) => (
                      <div key={idx} className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                        <p className="text-sm text-slate-700">
                          <span className="font-semibold text-slate-500">Frame {idx + 1}:</span> {caption}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Metadata */}
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <div className="grid grid-cols-2 gap-2 text-xs text-slate-600">
                  <p>Frames Processed: <span className="font-semibold">{result.num_frames}</span></p>
                  <p>Inference Time: <span className="font-semibold">{result.inference_time.toFixed(3)}s</span></p>
                  <p className="col-span-2">Device: <span className="font-semibold">{result.device}</span></p>
                </div>
              </div>
            </div>
          )}

          {!result && !loading && (
            <div className="h-full flex items-center justify-center text-slate-400">
              <p>Upload a video and click Generate to see results</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default VideoCaptionTab;
