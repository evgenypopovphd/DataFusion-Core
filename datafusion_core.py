# Фрагмент исходного кода программы DataFusion-Core
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
 
 
class DataFusionCore:
   def __init__(self):
       self.scaler = StandardScaler()
 
       self.model = RandomForestClassifier(
           n_estimators=100,
           random_state=42
       )
 
       self.trained = False
 
   def normalize_sensor_data(self, sensor_data):
       return self.scaler.fit_transform(
           sensor_data
       )
 
   def merge_data_streams(
       self,
       visual_data,
       sensor_data,
       telemetry_data
   ):
       return np.concatenate(
           (
               visual_data,
               sensor_data,
               telemetry_data
           ),
           axis=1
       )
 
   def train_model(
       self,
       fused_data,
       labels
   ):
       normalized = self.normalize_sensor_data(
           fused_data
       )
 
       self.model.fit(
           normalized,
           labels
       )
 
       self.trained = True
 
   def predict_vehicle_state(
       self,
       fused_input
   ):
       if not self.trained:
           raise RuntimeError(
               "Model is not trained"
           )
 
       normalized = self.scaler.transform(
           fused_input
       )
 
       prediction = self.model.predict(
           normalized
       )
 
       return prediction
 
   def generate_report(
       self,
       prediction
   ):
       return {
           "vehicle_status": prediction[0],
           "analysis_complete": True
       }
 
 
if __name__ == "__main__":
 
   visual_data = np.random.rand(100, 4)
   sensor_data = np.random.rand(100, 3)
   telemetry_data = np.random.rand(100, 2)
 
   labels = np.random.randint(
       0,
       2,
       100
   )
 
   fusion_core = DataFusionCore()
 
   fused_data = fusion_core.merge_data_streams(
       visual_data,
       sensor_data,
       telemetry_data
   )
 
   fusion_core.train_model(
       fused_data,
       labels
   )
 
   sample_input = fused_data[:1]
 
   prediction = fusion_core.predict_vehicle_state(
       sample_input
   )
 
   report = fusion_core.generate_report(
       prediction
   )
 
   print(report)