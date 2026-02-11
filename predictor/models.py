from django.db import models

class WaterUsageRecord(models.Model):
    ph = models.FloatField()
    turbidity = models.FloatField()
    chlorine = models.FloatField()
    lead = models.FloatField()
    nitrate = models.FloatField()
    hardness = models.FloatField()
    
    predicted_usage = models.CharField(max_length=50)
    timestamp = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.predicted_usage} at {self.timestamp.strftime('%Y-%m-%d %H:%M')}"

