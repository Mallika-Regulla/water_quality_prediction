from django import forms

class WaterUsageForm(forms.Form):
    ph = forms.FloatField(label="pH")
    turbidity = forms.FloatField(label="Turbidity (NTU)")
    chlorine = forms.FloatField(label="Chlorine (mg/L)")
    lead = forms.FloatField(label="Lead (mg/L)")
    nitrate = forms.FloatField(label="Nitrate (mg/L)")
    hardness = forms.FloatField(label="Hardness (mg/L)")
