# Final Submission Addendum

**Prepared:** 2 January 2027  
**Project:** COCO-Based Text-to-Image Generation  
**Program:** ElevanceSkills Generative AI Internship  
**Repository:** https://github.com/Yash2822/text-to-image-generative-ai

## 1. Purpose and precedence

The 40-page engineering report was prepared on 28 December 2026. This addendum records final checks completed on 2 January 2027. It supersedes earlier statements in the original report that browser PNG/ZIP downloads remained unverified. The original technical chapters, quantitative comparisons and dataset findings remain unchanged.

## 2. Repository and CI status

- Public repository: Yash2822/text-to-image-generative-ai.
- Latest published release: v1.2.0 (20 December 2026). It is an immutable historical release and predates the merged Gradio Studio upgrade PR #28. A new release is optional and is not required for internship submission.
- CI-verified main commit at this review: 4ffa872f9143c3a4ee4e47c7fd2ac2249a6112f8.
- GitHub Actions run #69, run ID 53270270396, completed successfully on 2 January 2027: [CI run #69](https://github.com/Yash2822/text-to-image-generative-ai/actions/runs/53270270396).
- Windows: **383 passed**, one upstream FastAPI/OpenTelemetry deprecation warning, 32.23 seconds.
- Ubuntu: **383 passed**, one upstream FastAPI/OpenTelemetry deprecation warning, 18.87 seconds.
- Dependency validation, application CLI checks and pytest completed successfully on both operating systems.

## 3. Gradio browser acceptance

After the original report was prepared, the project owner completed the outstanding browser acceptance checks:

- A generated PNG was downloaded through the Gradio interface and opened successfully.
- The complete session ZIP was downloaded through the browser, extracted and its contents checked.
- The session export includes the saved generation assets and metadata sidecars.
- Exact regeneration had already been manually confirmed.

The earlier caveats on report page 32 and page 35 describe the state at the 28 December report cut-off. They are superseded by this update. The history index still resides in active Gradio session state and is not automatically rebuilt after a server restart; this remains a documented operational limitation, not a failed download check.

## 4. COCO evidence archive integrity exception

The file uploaded for verification as internship_evidence_20261226_231403(4).zip is **not a valid complete ZIP archive** and must not be submitted.

Forensic inspection established:

- File size: 210,403,328 bytes.
- It begins with a ZIP local-file header, so it resembles a ZIP at the start.
- Its final local-file entry is lora_evaluation/images/base/prompt_07_seed_44.png.
- That entry declares 426,294 compressed bytes. Based on its header offset and filename length, the declared payload should end at byte 210,487,503, but the uploaded file ends at byte 210,403,328. The file is short by 84,175 bytes within that final payload.
- The ZIP central directory and end-of-central-directory record are absent. Python therefore raises BadZipFile.

This proves that the uploaded archive is incomplete. It does not prove that the original evidence source folder is damaged. Rebuild the archive from the original uncompressed evidence folder (or re-run the evidence collection process from the preserved source artifacts). Do not try to create a new archive by zipping the broken ZIP itself, and do not delete the original evidence folders.

Suggested PowerShell procedure, after replacing the source path with the actual original evidence directory:

    $Source = "C:\path\to\original_evidence_folder"
    $Output = "C:\Users\yashn\Downloads\internship_evidence_20270102_repacked.zip"
    if (Test-Path $Output) { Remove-Item $Output }
    Compress-Archive -Path (Join-Path $Source '*') -DestinationPath $Output -CompressionLevel Optimal
    python -m zipfile -t $Output
    Get-FileHash $Output -Algorithm SHA256

The command must finish successfully. Then check that python -m zipfile -t reports no errors and keep the SHA-256 value with the submission record.

The separate evaluation retry archive was previously verified as a readable ZIP with 74 entries and no corrupt members. The final report package ZIP was also verified with seven entries and successful CRC checks. These are separate files; the corrupt COCO audit/training archive does not invalidate them.

## 5. Administrative requirements checked

The project owner confirms:

- The report cover and official project details have been reviewed.
- No declaration, acknowledgement or signature is required.
- No plagiarism or AI-assistance disclosure is required.
- No maximum upload file size has been specified.
- The remaining portal and task requirements are otherwise in order.

## 6. Remaining owner-side actions

1. Recreate the COCO evidence ZIP from the original evidence folder and verify it with python -m zipfile -t.
2. Keep the verified final report PDF, the valid evaluation retry ZIP and the newly rebuilt COCO evidence ZIP together for submission.
3. Upload the final report, repository URL and evidence files required by the portal. Include the DOCX only if requested.
4. Open the uploaded files through the portal and save the successful submission receipt or screenshot.

No further GAN/LoRA training, architecture changes, dependency merges or optional release work is required for submission. Preserve datasets, model checkpoints and source evidence folders until evaluation and formal acceptance are complete. Submission is complete only when the portal confirms receipt; internship acceptance remains the evaluator's decision.
