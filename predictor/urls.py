from django.urls import path
from . import views
from django.shortcuts import redirect


urlpatterns = [
    path('', lambda request: redirect('predict_view'), name='home'),

    path('predict/', views.predict_view, name='predict_view'),
    path('dashboard/', views.dashboard_view, name='dashboard'), 
]
