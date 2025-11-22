# Frontend - Multi Vision-Language Captioning System

React-based user interface for the captioning system.

## Available Scripts

### `npm start`
Runs the app in development mode at [http://localhost:3000](http://localhost:3000)

### `npm run build`
Builds the app for production to the `build` folder

### `npm test`
Launches the test runner

## Features

- **4-Tab Interface**: Image, Video, Surveillance, Medical
- **File Upload**: Drag & drop support
- **Real-time Results**: Live caption generation
- **TTS Playback**: Text-to-speech for captions
- **Responsive Design**: Works on all devices
- **Modern UI**: TailwindCSS + Lucide icons

## Tech Stack

- React 18.2.0
- TailwindCSS 3.3.3
- Axios for API calls
- Lucide React for icons

## Configuration

Backend API URL is set in each component:
```javascript
const API_BASE_URL = 'http://localhost:5000';
```

Change this if backend runs on different port.
