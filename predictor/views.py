from django.shortcuts import render
from .forms import WaterUsageForm
from .models import WaterUsageRecord
from .ml_model import predict_quality  # Assuming your ML code is in ml_model.py

def predict_view(request):
    prediction = None
    if request.method == "POST":
        form = WaterUsageForm(request.POST)
        if form.is_valid():
            data = [
                form.cleaned_data['ph'],
                form.cleaned_data['turbidity'],
                form.cleaned_data['chlorine'],
                form.cleaned_data['lead'],
                form.cleaned_data['nitrate'],
                form.cleaned_data['hardness'],
            ]
            result = predict_quality(data)

            # Save to database
            WaterUsageRecord.objects.create(
                ph=data[0],
                turbidity=data[1],
                chlorine=data[2],
                lead=data[3],
                nitrate=data[4],
                hardness=data[5],
                predicted_usage=result['final_prediction']
            )

            prediction = result
    else:
        form = WaterUsageForm()

    return render(request, "predictor/predict.html", {"form": form, "prediction": prediction})


from sklearn.metrics import confusion_matrix
import numpy as np

def dashboard_view(request):
    # Example labels (replace with your actual values)
    y_true = ['Drinking', 'Irrigation', 'Industrial', 'Drinking', 'Irrigation', 'Drinking']
    y_pred = ['Drinking', 'Industrial', 'Industrial', 'Irrigation', 'Irrigation', 'Drinking']

    labels = ['Drinking', 'Irrigation', 'Industrial']
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    context = {
        'confusion_matrix': cm.tolist(),
        'labels': list(labels),
        'indices': range(len(labels))
    }
    return render(request, 'dashboard.html', context)
