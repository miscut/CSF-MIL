# CSF-MIL

This repository provides the implementation of CSF-MIL
for deep learning-based prediction of lymph node metastasis
in early gastric cancer using whole-slide images (WSIs).

## Journal Version

**Deep learning-based prediction of lymph node metastasis in
T1 gastric cancer using multiscale primary tumor WSI
and pathological variables**

The journal version extends our previous conference work by
integrating multiscale histopathological representations with
structured pathological variables.

The main extensions include:

- A Clinical Gated Fusion Module (CGFM) for adaptive integration
  of pathological variables with multiscale image features.
- A joint loss function with auxiliary supervision for image
  and pathological variable branches.
- Multicenter evaluation of lymph node metastasis prediction
  and exploratory evaluation of lymphovascular space invasion
  prediction.

[Source code and usage instructions](./Journal_version)

## EMBC Version

The original conference version focuses on cross-scale feature
fusion for histopathological whole-slide image analysis.

[Source code and usage instructions](./EMBC_version)

## Data Availability

The histopathological images and associated clinical data are
not publicly available but may be obtained from the corresponding
author upon reasonable request, subject to institutional approval.
