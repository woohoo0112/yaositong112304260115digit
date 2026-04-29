from flask import Flask, request, jsonify, render_template_string
import torch
import torch.nn as nn
from PIL import Image
import numpy as np
import os

app = Flask(__name__)

class BetterDNN(nn.Module):
    def __init__(self):
        super(BetterDNN, self).__init__()
        self.fc1 = nn.Linear(784, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.relu3 = nn.ReLU()
        self.dropout3 = nn.Dropout(0.3)
        
        self.fc4 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.dropout3(x)
        
        x = self.fc4(x)
        return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = BetterDNN().to(device)
model.load_state_dict(torch.load('best_model.pth', map_location=device))
model.eval()

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MNIST数字识别</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 600px;
            margin: 0 auto;
            padding: 20px;
            text-align: center;
            background-color: #f5f5f5;
        }
        .container {
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 {
            color: #333;
        }
        input[type="file"] {
            margin: 20px 0;
            padding: 10px;
            border: 2px dashed #ccc;
            border-radius: 5px;
            width: 100%;
            cursor: pointer;
        }
        button {
            background-color: #4CAF50;
            color: white;
            padding: 12px 30px;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 16px;
            margin-top: 10px;
        }
        button:hover {
            background-color: #45a049;
        }
        .result {
            margin-top: 30px;
            padding: 20px;
            background-color: #e8f5e9;
            border-radius: 5px;
        }
        .result h2 {
            color: #2e7d32;
        }
        .probabilities {
            margin-top: 15px;
            text-align: left;
        }
        .prob-item {
            display: flex;
            justify-content: space-between;
            padding: 5px 0;
            border-bottom: 1px solid #c8e6c9;
        }
        .img-preview {
            margin-top: 20px;
            max-width: 200px;
            max-height: 200px;
            border: 2px solid #ccc;
            border-radius: 5px;
        }
        .error {
            color: #c62828;
            background-color: #ffebee;
            padding: 10px;
            border-radius: 5px;
            margin-top: 15px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>📝 MNIST手写数字识别</h1>
        <p>上传一张28x28像素的手写数字图片进行识别</p>
        
        <form id="uploadForm" enctype="multipart/form-data">
            <input type="file" id="imageFile" accept="image/*" required>
            <br>
            <button type="submit">识别数字</button>
        </form>
        
        <div id="preview"></div>
        <div id="result"></div>
    </div>

    <script>
        document.getElementById('imageFile').addEventListener('change', function(e) {
            const reader = new FileReader();
            reader.onload = function(event) {
                document.getElementById('preview').innerHTML = 
                    '<img src="' + event.target.result + '" class="img-preview">';
            };
            reader.readAsDataURL(e.target.files[0]);
        });

        document.getElementById('uploadForm').addEventListener('submit', function(e) {
            e.preventDefault();
            const formData = new FormData();
            formData.append('image', document.getElementById('imageFile').files[0]);
            
            fetch('/predict', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                let resultHtml = '<div class="result">';
                resultHtml += '<h2>识别结果</h2>';
                resultHtml += '<p><strong>预测数字:</strong> ' + data.prediction + '</p>';
                resultHtml += '<p><strong>置信度:</strong> ' + (data.confidence * 100).toFixed(2) + '%</p>';
                resultHtml += '<div class="probabilities"><strong>各数字概率:</strong>';
                
                for (let i = 0; i < data.probabilities.length; i++) {
                    const prob = (data.probabilities[i] * 100).toFixed(2);
                    resultHtml += '<div class="prob-item"><span>' + i + '</span><span>' + prob + '%</span></div>';
                }
                
                resultHtml += '</div></div>';
                document.getElementById('result').innerHTML = resultHtml;
            })
            .catch(error => {
                document.getElementById('result').innerHTML = 
                    '<div class="error">上传失败: ' + error.message + '</div>';
            });
        });
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': '未上传图片'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': '未选择图片'}), 400
    
    try:
        image = Image.open(file.stream).convert('L')
        image = image.resize((28, 28))
        img_array = np.array(image).astype(np.float32) / 255.0
        img_tensor = torch.tensor(img_array.flatten()).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            prediction = int(torch.argmax(outputs, dim=1).cpu().numpy()[0])
        
        result = {
            'prediction': prediction,
            'confidence': float(probabilities[prediction]),
            'probabilities': [float(p) for p in probabilities],
            'message': '识别成功'
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
