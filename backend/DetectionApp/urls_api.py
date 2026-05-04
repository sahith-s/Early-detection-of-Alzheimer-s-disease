from django.urls import path
from . import views_api as v

urlpatterns = [
    path('auth/login/',         v.api_login,           name='api_login'),
    path('auth/register/',      v.api_register,        name='api_register'),
    path('auth/logout/',        v.api_logout,          name='api_logout'),
    path('dataset/upload/',     v.api_upload_dataset,  name='api_upload_dataset'),
    path('features/extract/',   v.api_extract_features,name='api_extract_features'),
    path('ml/train/',           v.api_train_ml,        name='api_train_ml'),
    path('ml/status/',          v.api_model_status,    name='api_model_status'),
    path('ml/logs/',            v.api_training_logs,   name='api_training_logs'),
    path('explainability/shap/',v.api_shap,            name='api_shap'),
    path('predict/batch/',      v.api_predict_batch,   name='api_predict_batch'),
    path('predict/single/',     v.api_predict_single,  name='api_predict_single'),
]
