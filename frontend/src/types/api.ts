export type ModelMode = 'fast' | 'accurate'

export type AnalysisMode = ModelMode | 'compare'
export interface Prediction {
  class_idx: number
  class_name: string
  plant: string
  disease: string
  confidence: number
}

export interface Result {
  model: string
  prediction: Prediction
  top_k: Prediction[]
  inference_time_ms: number
}

export type Results = Partial<Record<ModelMode, Result>>
export type Models = Record<ModelMode, {
  architecture: string
  parameters: number
  num_classes: number
  image_size: number[]
  metrics: { orig_acc: number, aug_acc: number, combined_f1: number }
}>
export interface Health { status: string, models_loaded: number, device: string }
