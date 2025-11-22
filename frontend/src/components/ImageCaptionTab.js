import React, { useState } from 'react';
import { Upload, Loader, Volume2, Sparkles } from 'lucide-react';
import axios from 'axios';

const API_BASE_URL = 'http://localhost:5000';

function ImageCaptionTab() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [selectedStyle, setSelectedStyle] = useState('descriptive');

  const styles = ['descriptive', 'poetic', 'dramatic', 'concise', 'technical'];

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
    formData.append('style', selectedStyle);

    try {
      const response = await axios.post(`${API_BASE_URL}/image-caption`, formData, {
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
        <Sparkles className="w-6 h-6 mr-2 text-primary" />
        Image Captioning with BLIP + Flan-T5 + LoRA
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
              id="image-upload"
            />
            <label htmlFor="image-upload" className="cursor-pointer">
              {previewUrl ? (
                <img src={previewUrl} alt="Preview" className="max-h-64 mx-auto rounded-lg shadow-sm" />
              ) : (
                <div className="py-12">
                  <Upload className="w-16 h-16 mx-auto text-slate-400 mb-4" />
                  <p className="text-slate-600 font-medium">Click to upload image</p>
                  <p className="text-sm text-slate-400 mt-2">PNG, JPG, JPEG up to 10MB</p>
                </div>
              )}
            </label>
          </div>

          {/* Style Selection */}
          <div className="mt-4">
            <label className="block text-sm font-medium text-slate-700 mb-2">
              Caption Style
            </label>
            <div className="grid grid-cols-3 gap-2">
              {styles.map((style) => (
                <button
                  key={style}
                  onClick={() => setSelectedStyle(style)}
                  className={`
                    px-3 py-2 rounded-md text-sm font-medium capitalize transition-all
                    ${selectedStyle === style
                      ? 'bg-primary text-white shadow-md'
                      : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                    }
                  `}
                >
                  {style}
                </button>
              ))}
            </div>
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
                Generating...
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
              {/* Base Caption */}
              <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
                <div className="flex items-start justify-between">
                  <div className="flex-1">
                    <h3 className="text-sm font-semibold text-blue-900 mb-2">Base Caption</h3>
                    <p className="text-slate-800">{result.base_caption}</p>
                  </div>
                  <button
                    onClick={() => handlePlayCaption(result.base_caption)}
                    className="ml-2 p-2 text-blue-600 hover:bg-blue-100 rounded-lg transition-colors"
                  >
                    <Volume2 className="w-5 h-5" />
                  </button>
                </div>
              </div>

              {/* Stylistic Variants */}
              <div>
                <h3 className="text-sm font-semibold text-slate-700 mb-3">Stylistic Variants</h3>
                <div className="space-y-3">
                  {result.variants.map((variant, idx) => (
                    <div key={idx} className="bg-slate-50 border border-slate-200 rounded-lg p-4">
                      <div className="flex items-start justify-between">
                        <div className="flex-1">
                          <span className="inline-block px-2 py-1 bg-slate-200 text-slate-700 text-xs font-medium rounded mb-2 capitalize">
                            {variant.style}
                          </span>
                          <p className="text-slate-800 text-sm">{variant.caption}</p>
                        </div>
                        <button
                          onClick={() => handlePlayCaption(variant.caption)}
                          className="ml-2 p-2 text-slate-600 hover:bg-slate-200 rounded-lg transition-colors"
                        >
                          <Volume2 className="w-4 h-4" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Metadata */}
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <p className="text-xs text-slate-600">
                  Inference Time: <span className="font-semibold">{result.inference_time.toFixed(3)}s</span>
                  {' | '}
                  Device: <span className="font-semibold">{result.device}</span>
                </p>
              </div>
            </div>
          )}

          {!result && !loading && (
            <div className="h-full flex items-center justify-center text-slate-400">
              <p>Upload an image and click Generate to see results</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default ImageCaptionTab;
