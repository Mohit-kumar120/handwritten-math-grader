#!/bin/bash
# deploy.sh

echo "Starting deployment of Math Grading System..."

# Build Docker image
echo "Building Docker image..."
docker build -t math-grader:latest .

# Tag for registry
docker tag math-grader:latest your-registry/math-grader:latest

# Push to registry
echo "Pushing to registry..."
docker push your-registry/math-grader:latest

# Deploy to production
echo "Deploying to production..."
kubectl apply -f deployment/kubernetes/

# Wait for deployment to complete
kubectl rollout status deployment/math-grader

echo "Deployment completed successfully!"
