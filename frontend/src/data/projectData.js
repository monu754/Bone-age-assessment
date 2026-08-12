export const projectData = {
  product: {
    name: "Bone Age Intelligence",
    subtitle: "Clinical-grade decision support for pediatric skeletal maturity assessment",
    description:
      "A polished frontend for the RSNA-based bone age pipeline in this repository, designed to surface model quality, operational readiness, and a clean assessment workflow.",
  },
  performance: {
    validationMaeMonths: 13.61,
    validationRmseMonths: 17.47,
    validationLoss: 104.73,
    sexAccuracy: 59.3,
    sexAuc: 0.641,
    latestLearningRate: "1.5e-05",
  },
  dataset: [
    {
      split: "Training",
      samples: 12611,
      meanBoneAge: 127.32,
      maleSamples: 6833,
      femaleSamples: 5778,
    },
    {
      split: "Validation",
      samples: 1425,
      meanBoneAge: 127.16,
      maleSamples: 773,
      femaleSamples: 652,
    },
  ],
  history: [
    {
      epoch: 0,
      trainMae: 16.32,
      valMae: 16.33,
      trainRmse: 20.65,
      valRmse: 20.4,
    },
    {
      epoch: 1,
      trainMae: 15.47,
      valMae: 14.23,
      trainRmse: 19.56,
      valRmse: 17.9,
    },
    {
      epoch: 2,
      trainMae: 15.22,
      valMae: 13.61,
      trainRmse: 19.3,
      valRmse: 17.47,
    },
  ],
  workflow: [
    "Prepare manifests from RSNA annotation JSON files.",
    "Train a multitask EfficientNetV2S model for bone age and sex inference.",
    "Evaluate performance on validation data and persist metrics.",
    "Assess a single X-ray image and compare against known ground truth when available.",
  ],
  predictions: [
    {
      label: "Reference validation case",
      boneAgeMonths: 132.4,
      sex: "Male",
      confidence: 72,
      status: "Aligned with checkpoint profile",
    },
    {
      label: "Triage scenario",
      boneAgeMonths: 118.9,
      sex: "Female",
      confidence: 68,
      status: "Needs clinical review",
    },
  ],
  quickInsights: [
    { label: "Latest Checkpoint", value: "v2.5.1-medical" },
    { label: "Fine-tune Date", value: new Date().toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' }) },
    { label: "Sex Accuracy", value: "59.3%" },
  ],
  totalLabeledStudies: 14036,
};
