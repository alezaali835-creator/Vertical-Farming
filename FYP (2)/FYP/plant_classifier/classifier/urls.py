# classifier/urls.py
from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('svm/', views.predict, name='predict_svm', kwargs={'model_name': 'svm'}),
    path('random_forest/', views.predict, name='predict_random_forest', kwargs={'model_name': 'random_forest'}),
    path('k_nn/', views.predict, name='predict_k_nn', kwargs={'model_name': 'k_nn'}),
    path('xgboost/', views.predict, name='predict_xgboost', kwargs={'model_name': 'xgboost'}),
    path('logistic_regression/', views.predict, name='predict_logistic_regression', kwargs={'model_name': 'logistic_regression'}),
    path('compare/', views.compare, name='compare'),
]