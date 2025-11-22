# Usage Examples

This document provides practical examples for using each module of the Multi Vision-Language Captioning System.

## 📸 Image Captioning Examples

### Example 1: Basic Image Captioning

**Input**: A photo of a dog in a park

**Request**:
```bash
curl -X POST http://localhost:5000/image-caption \
  -F "image=@dog_park.jpg" \
  -F "style=descriptive"
```

**Response**:
```json
{
  "base_caption": "a brown dog playing with a ball in a grassy park",
  "variants": [
    {
      "style": "descriptive",
      "caption": "A medium-sized brown dog energetically playing with a red ball on lush green grass in a sunny park setting"
    },
    {
      "style": "poetic",
      "caption": "Beneath the golden sun, a joyful canine dances with its crimson sphere upon nature's emerald carpet"
    },
    {
      "style": "dramatic",
      "caption": "In an explosive burst of energy, the magnificent beast pursues its treasured orb across the verdant battlefield"
    },
    {
      "style": "concise",
      "caption": "Dog playing with ball in park"
    },
    {
      "style": "technical",
      "caption": "Canis familiaris specimen exhibiting recreational behavior with spherical object in outdoor recreational area"
    }
  ],
  "inference_time": 0.523,
  "device": "cuda:0"
}
```

### Example 2: Multiple Style Comparison

**Use Case**: Generate captions in all available styles for content creation

**Python Code**:
```python
import requests

styles = ['descriptive', 'poetic', 'dramatic', 'concise', 'technical']
results = {}

for style in styles:
    with open('sunset.jpg', 'rb') as f:
        response = requests.post(
            'http://localhost:5000/image-caption',
            files={'image': f},
            data={'style': style}
        )
        results[style] = response.json()

# Compare results
for style, result in results.items():
    print(f"\n{style.upper()}:")
    print(result['base_caption'])
```

## 🎥 Video Captioning Examples

### Example 3: Short Video Summary

**Input**: 30-second video of a birthday party

**Request**:
```bash
curl -X POST http://localhost:5000/video-caption \
  -F "video=@birthday_party.mp4"
```

**Response**:
```json
{
  "caption": "A group of people celebrating a birthday party with cake, balloons, and presents in a decorated room",
  "num_frames": 60,
  "frame_captions": [
    "people gathered around a table",
    "a birthday cake with candles",
    "children opening presents",
    "balloons and decorations",
    "people singing and clapping"
  ],
  "inference_time": 3.245,
  "device": "cuda:0"
}
```

### Example 4: Video Analysis Workflow

**Python Code**:
```python
import requests
import json

def analyze_video(video_path):
    """Analyze video and save results"""
    
    with open(video_path, 'rb') as f:
        response = requests.post(
            'http://localhost:5000/video-caption',
            files={'video': f}
        )
    
    result = response.json()
    
    # Save results
    output_file = video_path.replace('.mp4', '_analysis.json')
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"Video Summary: {result['caption']}")
    print(f"Processed {result['num_frames']} frames in {result['inference_time']:.2f}s")
    
    return result

# Use it
analyze_video('my_video.mp4')
```

## 🕵️ Surveillance Captioning Examples

### Example 5: Security Footage Analysis

**Input**: 5-minute surveillance video from a parking lot

**Request**:
```bash
curl -X POST http://localhost:5000/surveillance-caption \
  -F "video=@parking_lot_footage.mp4"
```

**Response**:
```json
{
  "events": [
    {
      "event_id": 1,
      "start_time": 0.0,
      "end_time": 45.2,
      "duration": 45.2,
      "caption": "Empty parking lot with parked cars",
      "start_timestamp": "00:00:00,000",
      "end_timestamp": "00:00:45,200"
    },
    {
      "event_id": 2,
      "start_time": 45.2,
      "end_time": 78.5,
      "duration": 33.3,
      "caption": "A person walking through the parking lot",
      "start_timestamp": "00:00:45,200",
      "end_timestamp": "00:01:18,500"
    },
    {
      "event_id": 3,
      "start_time": 78.5,
      "end_time": 120.0,
      "duration": 41.5,
      "caption": "A car entering and parking in the lot",
      "start_timestamp": "00:01:18,500",
      "end_timestamp": "00:02:00,000"
    }
  ],
  "num_events": 3,
  "srt_content": "1\n00:00:00,000 --> 00:00:45,200\nEmpty parking lot with parked cars\n\n2\n00:00:45,200 --> 00:01:18,500\nA person walking through the parking lot\n\n3\n00:01:18,500 --> 00:02:00,000\nA car entering and parking in the lot\n\n",
  "srt_file": "20241111_035300_parking_lot_footage.srt",
  "inference_time": 5.678,
  "device": "cuda:0"
}
```

### Example 6: Download SRT Subtitles

**Use Case**: Get timestamped captions for video player

```bash
# Download the SRT file
curl -O http://localhost:5000/download/20241111_035300_parking_lot_footage.srt
```

**SRT File Content**:
```srt
1
00:00:00,000 --> 00:00:45,200
Empty parking lot with parked cars

2
00:00:45,200 --> 00:01:18,500
A person walking through the parking lot

3
00:01:18,500 --> 00:02:00,000
A car entering and parking in the lot
```

## 🩺 Medical Image Captioning Examples

### Example 7: Chest X-Ray Analysis

**Input**: Chest X-ray showing pneumonia

**Request**:
```bash
curl -X POST http://localhost:5000/medical-caption \
  -F "image=@chest_xray.jpg"
```

**Response**:
```json
{
  "captions": [
    {
      "rank": 1,
      "caption": "Bilateral lower lobe infiltrates consistent with pneumonia.",
      "similarity_score": 0.892,
      "confidence": 89.2
    },
    {
      "rank": 2,
      "caption": "Patchy airspace opacities in the right lung.",
      "similarity_score": 0.856,
      "confidence": 85.6
    },
    {
      "rank": 3,
      "caption": "Consolidation in the right middle lobe.",
      "similarity_score": 0.823,
      "confidence": 82.3
    },
    {
      "rank": 4,
      "caption": "Pulmonary edema with bilateral infiltrates.",
      "similarity_score": 0.798,
      "confidence": 79.8
    },
    {
      "rank": 5,
      "caption": "Aspiration pneumonia in the right lower lobe.",
      "similarity_score": 0.765,
      "confidence": 76.5
    }
  ],
  "num_retrieved": 5,
  "inference_time": 0.187,
  "device": "cuda:0"
}
```

### Example 8: Batch Medical Image Processing

**Python Code**:
```python
import requests
import os
from pathlib import Path

def process_medical_images(image_dir, output_file):
    """Process multiple medical images and save results"""
    
    results = []
    
    for image_file in Path(image_dir).glob('*.jpg'):
        print(f"Processing {image_file.name}...")
        
        with open(image_file, 'rb') as f:
            response = requests.post(
                'http://localhost:5000/medical-caption',
                files={'image': f}
            )
        
        if response.status_code == 200:
            data = response.json()
            results.append({
                'filename': image_file.name,
                'top_finding': data['captions'][0]['caption'],
                'confidence': data['captions'][0]['confidence'],
                'all_findings': data['captions']
            })
    
    # Save results
    import json
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Processed {len(results)} images. Results saved to {output_file}")

# Use it
process_medical_images('xray_images/', 'medical_analysis_results.json')
```

## 🔊 Text-to-Speech Examples

### Example 9: Play Caption Audio

**JavaScript Code** (Frontend):
```javascript
async function playCaption(text) {
  try {
    const response = await fetch('http://localhost:5000/tts', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({ text })
    });
    
    const audioBlob = await response.blob();
    const audioUrl = URL.createObjectURL(audioBlob);
    const audio = new Audio(audioUrl);
    await audio.play();
  } catch (error) {
    console.error('Error playing audio:', error);
  }
}

// Use it
playCaption('A beautiful sunset over the ocean');
```

## 📊 Metrics and Evaluation Examples

### Example 10: Get System Metrics

**Request**:
```bash
curl http://localhost:5000/metrics
```

**Response**:
```json
{
  "image": {
    "count": 45,
    "total_time": 23.456,
    "avg_time": 0.521
  },
  "video": {
    "count": 12,
    "total_time": 38.902,
    "avg_time": 3.242
  },
  "surveillance": {
    "count": 5,
    "total_time": 28.390,
    "avg_time": 5.678
  },
  "medical": {
    "count": 30,
    "total_time": 5.610,
    "avg_time": 0.187
  }
}
```

### Example 11: Model Comparison

**Command**:
```bash
cd backend
python evaluate_models.py --num_samples 50
```

**Output** (logs/model_comparison_summary.json):
```json
{
  "CNN-LSTM": {
    "bleu": {
      "mean": 0.2345,
      "std": 0.0456
    },
    "rouge_l": {
      "mean": 0.3123,
      "std": 0.0523
    },
    "inference_time": {
      "mean": 0.234,
      "std": 0.023
    }
  },
  "BLIP": {
    "bleu": {
      "mean": 0.4567,
      "std": 0.0678
    },
    "rouge_l": {
      "mean": 0.5234,
      "std": 0.0612
    },
    "inference_time": {
      "mean": 0.456,
      "std": 0.034
    }
  },
  "BLIP+Flan-T5+LoRA": {
    "bleu": {
      "mean": 0.5678,
      "std": 0.0534
    },
    "rouge_l": {
      "mean": 0.6345,
      "std": 0.0567
    },
    "inference_time": {
      "mean": 0.523,
      "std": 0.045
    }
  }
}
```

## 🎯 Real-World Use Cases

### Use Case 1: Content Accessibility
Generate alt-text for images on a website:
```python
def generate_alt_text(image_url):
    response = requests.post(
        'http://localhost:5000/image-caption',
        files={'image': requests.get(image_url).content},
        data={'style': 'descriptive'}
    )
    return response.json()['base_caption']
```

### Use Case 2: Video Indexing
Create searchable video database:
```python
def index_video_library(video_dir):
    index = {}
    for video in Path(video_dir).glob('*.mp4'):
        result = analyze_video(str(video))
        index[video.name] = {
            'summary': result['caption'],
            'keywords': extract_keywords(result['caption'])
        }
    return index
```

### Use Case 3: Security Monitoring
Alert on specific events:
```python
def monitor_surveillance(video_path, alert_keywords):
    result = requests.post(
        'http://localhost:5000/surveillance-caption',
        files={'video': open(video_path, 'rb')}
    ).json()
    
    alerts = []
    for event in result['events']:
        if any(keyword in event['caption'].lower() for keyword in alert_keywords):
            alerts.append(event)
    
    return alerts

# Use it
alerts = monitor_surveillance('camera1.mp4', ['person', 'vehicle', 'suspicious'])
```

### Use Case 4: Medical Report Assistance
Suggest findings for radiologist review:
```python
def assist_radiologist(xray_path):
    result = requests.post(
        'http://localhost:5000/medical-caption',
        files={'image': open(xray_path, 'rb')}
    ).json()
    
    high_confidence = [
        c for c in result['captions'] 
        if c['confidence'] > 80
    ]
    
    return {
        'suggested_findings': high_confidence,
        'requires_review': len(high_confidence) > 0
    }
```

## 💡 Tips and Best Practices

1. **Image Quality**: Use high-resolution images (min 224x224) for better results
2. **Video Length**: Keep videos under 5 minutes for optimal processing
3. **Batch Processing**: Process multiple files in parallel for efficiency
4. **Error Handling**: Always check response status codes
5. **Caching**: Cache frequently used model outputs
6. **Rate Limiting**: Implement delays between requests for large batches

---

For more examples and advanced usage, see the API documentation and source code.
