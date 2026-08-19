use std::io::ErrorKind;
use std::path::Path;

use tempfile::TempDir;
use tokio::io::AsyncRead;
use tracing::warn;

use uv_cache::{Cache, CacheBucket};
use uv_distribution_filename::SourceDistExtension;
use uv_distribution_types::{BuildableSource, HashPolicy};
use uv_extract::hash::{HashReader, Hasher};
use uv_fs::rename_with_retry;
use uv_pypi_types::{HashAlgorithm, HashDigest};

use crate::error::Error;

/// The checks required before an extracted source archive can be published.
pub(super) struct ArchiveValidation<'a> {
    /// Additional hashes to generate beyond those required for validation.
    pub(super) extra_algorithms: &'a [HashAlgorithm],
    /// The caller's trusted hash policy.
    pub(super) hashes: HashPolicy<'a>,
    /// Every digest from a cache revision being repaired must remain unchanged.
    pub(super) existing_hashes: &'a [HashDigest],
    pub(super) expected_size: Option<u64>,
}

/// An extracted source archive that satisfies its requested size and hash checks.
///
/// The staging directory and fields are private to this module. Callers can only obtain this type
/// through [`Self::extract`], and publishing it consumes the value. Dropping it without publishing
/// removes the staged files.
pub(super) struct ValidatedSourceArchive {
    staging_dir: TempDir,
    hashes: Vec<HashDigest>,
    size: u64,
}

impl ValidatedSourceArchive {
    /// Extract into a fresh temporary directory and validate the complete archive before returning.
    pub(super) async fn extract(
        reader: impl AsyncRead + Unpin,
        source: &BuildableSource<'_>,
        ext: SourceDistExtension,
        cache: &Cache,
        validation: ArchiveValidation<'_>,
    ) -> Result<Self, Error> {
        let staging_dir = tempfile::tempdir_in(cache.bucket(CacheBucket::SourceDistributions))
            .map_err(Error::CacheWrite)?;

        // Include every algorithm needed to validate the caller's policy or repair an old revision.
        let mut algorithms = validation.hashes.algorithms();
        algorithms.extend_from_slice(validation.extra_algorithms);
        algorithms.extend(validation.existing_hashes.iter().map(HashDigest::algorithm));
        algorithms.sort();
        algorithms.dedup();
        let mut hashers = algorithms
            .iter()
            .copied()
            .map(Hasher::from)
            .collect::<Vec<_>>();
        let mut hasher = HashReader::new(reader, &mut hashers);

        let verify_hashes =
            validation.hashes.requires_validation() || !validation.existing_hashes.is_empty();
        let extraction_error =
            match uv_extract::stream::archive(&mut hasher, ext, staging_dir.path()).await {
                Ok(_) => None,
                Err(err) if !verify_hashes => return Err(Error::Extract(source.to_string(), err)),
                // Hash the remaining bytes before reporting an extraction error. A malformed
                // replacement should still produce a hash mismatch; trusted malformed bytes
                // should retain their extraction error.
                Err(err) => Some(err),
            };

        if verify_hashes || !algorithms.is_empty() || validation.expected_size.is_some() {
            hasher.finish().await.map_err(Error::HashExhaustion)?;
        }
        let size = hasher.bytes_read();
        if let Some(expected) = validation.expected_size
            && size != expected
        {
            return Err(Error::MismatchedSize {
                distribution: source.to_string(),
                expected,
                actual: size,
            });
        }

        let hashes = hashers
            .into_iter()
            .map(HashDigest::from)
            .collect::<Vec<_>>();
        if validation.hashes.requires_validation() && !validation.hashes.matches(&hashes) {
            return Err(Error::hash_mismatch(
                source.to_string(),
                validation.hashes.digests(),
                &hashes,
            ));
        }
        for existing in validation.existing_hashes {
            if !hashes.contains(existing) {
                return Err(Error::CacheHeal(source.to_string(), existing.algorithm()));
            }
        }
        if let Some(err) = extraction_error {
            return Err(Error::Extract(source.to_string(), err));
        }

        Ok(Self {
            staging_dir,
            hashes,
            size,
        })
    }

    /// Move the validated source tree into its cache entry and return the archive's hashes and size.
    pub(super) async fn publish(self, target: &Path) -> Result<(Vec<HashDigest>, u64), Error> {
        let extracted = match uv_extract::strip_component(self.staging_dir.path()) {
            Ok(top_level) => top_level,
            Err(uv_extract::Error::NonSingularArchive(_)) => self.staging_dir.path().to_path_buf(),
            Err(err) => {
                return Err(Error::Extract(
                    self.staging_dir.path().to_string_lossy().into_owned(),
                    err,
                ));
            }
        };

        fs_err::tokio::create_dir_all(target.parent().expect("Cache entry to have parent"))
            .await
            .map_err(Error::CacheWrite)?;
        if let Err(err) = rename_with_retry(extracted, target).await {
            // Another task may have published the same revision. Accept an existing directory,
            // accounting for the different errors returned by Unix and Windows.
            if matches!(
                err.kind(),
                ErrorKind::AlreadyExists | ErrorKind::DirectoryNotEmpty
            ) && fs_err::tokio::symlink_metadata(target)
                .await
                .is_ok_and(|metadata| metadata.is_dir())
            {
                warn!("Directory already exists: {}", target.display());
            } else {
                return Err(Error::CacheWrite(err));
            }
        }

        Ok((self.hashes, self.size))
    }
}

#[cfg(test)]
mod tests {
    use uv_distribution_filename::LegacySourceDistExtension;
    use uv_distribution_types::{DirectSourceUrl, SourceUrl};
    use uv_redacted::DisplaySafeUrl;

    use super::*;

    // Two zero-filled records form an empty, valid tar archive.
    const EMPTY_TAR: &[u8] = &[0; 1024];
    const TAR: SourceDistExtension = SourceDistExtension::Legacy(LegacySourceDistExtension::Tar);

    fn cache() -> anyhow::Result<Cache> {
        let cache = Cache::temp()?;
        fs_err::create_dir_all(cache.bucket(CacheBucket::SourceDistributions))?;
        Ok(cache)
    }

    async fn extract(
        cache: &Cache,
        hashes: HashPolicy<'_>,
        existing_hashes: &[HashDigest],
    ) -> Result<ValidatedSourceArchive, Error> {
        let _preview = uv_preview::test::with_features(&[]);
        let url = DisplaySafeUrl::parse("https://example.com/source.tar").expect("valid test URL");
        let source = BuildableSource::Url(SourceUrl::Direct(DirectSourceUrl {
            url: &url,
            subdirectory: None,
            ext: TAR,
        }));
        ValidatedSourceArchive::extract(
            EMPTY_TAR,
            &source,
            TAR,
            cache,
            ArchiveValidation {
                extra_algorithms: &[],
                hashes,
                existing_hashes,
                expected_size: Some(EMPTY_TAR.len() as u64),
            },
        )
        .await
    }

    #[tokio::test]
    async fn rejected_archive_is_removed() -> anyhow::Result<()> {
        let cache = cache()?;
        let wrong_hash = HashDigest::from(Hasher::from(HashAlgorithm::Sha256));
        let result = extract(&cache, HashPolicy::All(&[wrong_hash]), &[]).await;
        assert!(matches!(result, Err(Error::MismatchedHashes { .. })));
        assert!(
            fs_err::read_dir(cache.bucket(CacheBucket::SourceDistributions))?
                .next()
                .is_none()
        );
        Ok(())
    }

    #[tokio::test]
    async fn validated_archive_owns_staging_directory() -> anyhow::Result<()> {
        let cache = cache()?;
        let existing_hash = HashDigest {
            algorithm: HashAlgorithm::Sha512,
            digest: "8efb4f73c5655351c444eb109230c556d39e2c7624e9c11abc9e3fb4b9b9254218cc5085b454a9698d085cfa92198491f07a723be4574adc70617b73eb0b6461".into(),
        };
        let archive = extract(
            &cache,
            HashPolicy::None,
            std::slice::from_ref(&existing_hash),
        )
        .await?;
        assert_eq!(archive.hashes, [existing_hash]);
        assert_eq!(archive.size, EMPTY_TAR.len() as u64);
        let staging_dir = archive.staging_dir.path().to_path_buf();
        assert!(staging_dir.is_dir());
        drop(archive);
        assert!(!staging_dir.exists());
        Ok(())
    }

    #[tokio::test]
    async fn failed_publication_removes_staging_directory() -> anyhow::Result<()> {
        let cache = cache()?;
        let archive = extract(&cache, HashPolicy::None, &[]).await?;
        let staging_dir = archive.staging_dir.path().to_path_buf();
        let target = cache
            .bucket(CacheBucket::SourceDistributions)
            .join("published");
        assert!(matches!(
            archive.publish(&target).await,
            Err(Error::Extract(_, uv_extract::Error::EmptyArchive))
        ));
        assert!(!staging_dir.exists());
        assert!(!target.exists());
        Ok(())
    }
}
