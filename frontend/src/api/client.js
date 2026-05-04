import axios from 'axios';

const api = axios.create({
  baseURL: '/api',
  headers: { 'Content-Type': 'application/json' },
});

export const authAPI = {
  login:    (data) => api.post('/auth/login/', data),
  register: (data) => api.post('/auth/register/', data),
  logout:   ()     => api.post('/auth/logout/'),
};

export const datasetAPI = {
  upload: (file) => {
    const fd = new FormData();
    fd.append('file', file);
    return api.post('/dataset/upload/', fd, { headers: { 'Content-Type': 'multipart/form-data' } });
  },
};

export const featuresAPI = {
  extract: () => api.post('/features/extract/'),
};

export const mlAPI = {
  status:  ()        => api.get('/ml/status/'),
  train:   ()        => api.get('/ml/train/'),
  retrain: ()        => api.get('/ml/train/?retrain=1'),
  logs:    ()        => api.get('/ml/logs/'),
};

export const explainAPI = {
  shap: () => api.get('/explainability/shap/'),
};

export const predictAPI = {
  batch:        (file) => {
    const fd = new FormData();
    fd.append('file', file);
    return api.post('/predict/batch/', fd, { headers: { 'Content-Type': 'multipart/form-data' } });
  },
  getFeatures:  () => api.get('/predict/single/'),
  single:       (data) => api.post('/predict/single/', data),
};

export default api;
