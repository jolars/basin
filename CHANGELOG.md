# Changelog

## [4.2.2](https://github.com/jolars/basin/compare/v4.2.1...v4.2.2) (2027-01-02)

### Bug Fixes

- **deps:** update rust crate pounce-rs to v0.25.0 (#187) ([`08f53e9`](https://github.com/jolars/basin/commit/08f53e95361123309a2d529d461fe4aff18caab9))

## [4.2.1](https://github.com/jolars/basin/compare/v4.2.0...v4.2.1) (2026-12-25)

### Bug Fixes

- **deps:** update rust crate pounce-rs to v0.24.1 (#181) ([`f73b21f`](https://github.com/jolars/basin/commit/f73b21fa3093d0ae22034ee9a5238bffa481fd92))
- bound rounding error in grouped L2 norms ([`061f1f1`](https://github.com/jolars/basin/commit/061f1f138bf23651895023eef700ed5b53d8502c))
- **deps:** update rust crate pounce-rs to v0.24.0 (#180) ([`4886448`](https://github.com/jolars/basin/commit/48864481bd8e33346beb778b0571626506605e47))
- **deps:** update rust crate pounce-rs to v0.23.0 (#178) ([`f8be7dc`](https://github.com/jolars/basin/commit/f8be7dc65d2e0376beff2892724844b0236386d3))
- **deps:** update rust crate pounce-rs to v0.22.0 (#172) ([`12841f2`](https://github.com/jolars/basin/commit/12841f204b908b694d680af8ff87aa39d3a67739))

### Performance Improvements

- vectorize dense matrix finiteness scans ([`ed59555`](https://github.com/jolars/basin/commit/ed59555f961ed73bc6fd90386991a85d0ccae6e6))
- accelerate stable norms for dense backends ([`f3771aa`](https://github.com/jolars/basin/commit/f3771aa2c39619fd3a8fd423cbdcd9f7a0ef2db9))
- accelerate stable Euclidean norms for Vec ([`507fa69`](https://github.com/jolars/basin/commit/507fa692cb840ee5850868073c7396fd0834b4c0))
- interleave Householder dot products in portable TRF ([`1f8fbac`](https://github.com/jolars/basin/commit/1f8fbac67783428cc5cc17199028ed48045a6a13))
- accelerate `DenseMatrix` matrix-vector products ([`a66a9fd`](https://github.com/jolars/basin/commit/a66a9fd9515d394086ac8cf993087516cd401bb6))
- fuse L-BFGS vector updates with dot products ([`d3914ff`](https://github.com/jolars/basin/commit/d3914ff83ec4fa487d44ec0c063c431588c636ee))
- vectorize L-BFGS finiteness checks ([`9e6b590`](https://github.com/jolars/basin/commit/9e6b590d84f6bfa897ad0aa2cb1fe95b38fc905c))
- vectorize `Vec` dot products ([`89bd97f`](https://github.com/jolars/basin/commit/89bd97f9f038480879a1f33c4e5bcbd8ec302adb))
- accelerate ndarray symmetric eigendecomposition with LAPACK ([`30f8f4c`](https://github.com/jolars/basin/commit/30f8f4cb75ccd3cd7cbbe6c7865db87e89722047))

## [4.2.0](https://github.com/jolars/basin/compare/v4.1.0...v4.2.0) (2026-12-17)

### Features

- add cubic polynomial solver with real coefs ([`0bd38c5`](https://github.com/jolars/basin/commit/0bd38c534321409e1364a829f5dd0bd9ae0ffede))
- add unbracketed Newton and secant root solvers ([`a4fd2a1`](https://github.com/jolars/basin/commit/a4fd2a14f8d4c7737a3e5a7dee974e21a94585e8))
- support exact least-squares checkpoints ([`833f241`](https://github.com/jolars/basin/commit/833f241b5a552f6e03e7b02bc77ba2b2eddf34c8)), fixes [#164](https://github.com/jolars/basin/issues/164)
- reuse evaluated costs during solver initialization ([`7dd4438`](https://github.com/jolars/basin/commit/7dd4438074aa12cf19757556580597db8f12f3a7))

### Bug Fixes

- **deps:** patch `time` and `serde_with` ([`051c5b8`](https://github.com/jolars/basin/commit/051c5b8c858308c17b3059b00b8009c7b102b317))
- **deps:** patch vulnerable CSS selector dependency ([`7c98d24`](https://github.com/jolars/basin/commit/7c98d244c8bc560601d59efbf677c8f944631a7b))

## [4.1.0](https://github.com/jolars/basin/compare/v4.0.0...v4.1.0) (2026-12-09)

### Features

- track the best feasible `Cobyla` trial ([`eb33cae`](https://github.com/jolars/basin/commit/eb33cae7e922b060579ef7dbed8807e1671643bf))

### Bug Fixes

- accept changing residual rows in reflective TRF ([`49c8a1e`](https://github.com/jolars/basin/commit/49c8a1efd4ab1f2cb70c87822cb07cbc2020ec2f))
- stop unbounded L-BFGS when a step rounds away ([`09c448a`](https://github.com/jolars/basin/commit/09c448ab7fa908135aef53d0dc846543fb17bc74))

### Performance Improvements

- reduce solver reporting overhead ([`d0b8624`](https://github.com/jolars/basin/commit/d0b86242b87402ba6fc4bcad8c3794569e2d0df0))
- make feasible trial tracking opt-in for `Cobyla` ([`3cf9077`](https://github.com/jolars/basin/commit/3cf9077d512ae6377d91629ed3653f9f42c2e21e))
- streamline retained solves and L-BFGS-B stopping ([`c23c035`](https://github.com/jolars/basin/commit/c23c0352655e5c7c441781bb7ad5ad7f1235ea08)), refs [#140](https://github.com/jolars/basin/issues/140)
- reduce short L-BFGS solve overhead ([`cef4b7e`](https://github.com/jolars/basin/commit/cef4b7e9fd8f132ab5fdf027ec168d9775ce6da1)), fixes [#140](https://github.com/jolars/basin/issues/140)
- use BLAS for large nalgebra products and rank-one updates ([`157cfbf`](https://github.com/jolars/basin/commit/157cfbfb134a39d62e592706840de836a722e389))
- use LAPACK for large ndarray Cholesky solves ([`44b7554`](https://github.com/jolars/basin/commit/44b755460e7ad4b84232d60acf47053d001dfb76))
- dispatch dense Gram products to BLAS SYRK ([`3e98b71`](https://github.com/jolars/basin/commit/3e98b71792d9ef1c2c8dda6e68b20ac87c180f12))
- vectorize dot products in TNC preconditioning ([`f6d80cf`](https://github.com/jolars/basin/commit/f6d80cf71a6103648bed7d909fd9ed85318b9a5e))
- accelerate dense linear constraint products ([`8d0b568`](https://github.com/jolars/basin/commit/8d0b568ca2cb0c74f1c17303e2b78d0756011444))
- use native nalgebra and faer dot kernels ([`0d60032`](https://github.com/jolars/basin/commit/0d60032ebe40316d6a8de285007982083892ac50))
- reuse the initial line-search slope in L-BFGS ([`755eb86`](https://github.com/jolars/basin/commit/755eb8646076a7b24cb16cf0a900ee846284f429))
- accelerate ndarray matrix-vector and rank-one kernels ([`4b73f1e`](https://github.com/jolars/basin/commit/4b73f1edb89eb176396db6cddf745d2c8624cc11))
- use ndarray matrix multiplication for Gram matrices ([`66998c6`](https://github.com/jolars/basin/commit/66998c64a323ea2c51d90ae6c3928d92c2c8d12b))
- use ndarray dot products in L-BFGS recursion ([`ef70e8a`](https://github.com/jolars/basin/commit/ef70e8ab99e3b18e40e2ee523d55898108dd03a9))
- speed up nonlinear conjugate gradient ([`810f391`](https://github.com/jolars/basin/commit/810f391f56af5ac1dbd6b834cd17d8c0afb74660))
- reuse Powell geometry and model update buffers ([`37c88c4`](https://github.com/jolars/basin/commit/37c88c4c943fe3811cd88c59f503b6eebe62a7eb))
- reuse SLSQP least-squares scratch ([`300686f`](https://github.com/jolars/basin/commit/300686fc705969251be00927484f816d7c236b47))
- extend fixed nalgebra eigensolves ([`525e0e0`](https://github.com/jolars/basin/commit/525e0e0f72345fd9d9965dad94f9371887b58bfa))
- reuse scratch for fixed-size pivoted QR solves ([`55b47e4`](https://github.com/jolars/basin/commit/55b47e42c4ecb1ef4fe0f5faa5d07ab1db470da4))
- use nalgebra eigensolver for fixed 8x8 matrices ([`8b42dda`](https://github.com/jolars/basin/commit/8b42dda4e71d75f27a97b35ea3da850da3de00fa))
- try the interior step in two-column TRF models ([`4fedc5e`](https://github.com/jolars/basin/commit/4fedc5e846853ee408c8134eceed69bb6cd31606))
- reuse the `Steihaug` residual for model reduction ([`fc79c60`](https://github.com/jolars/basin/commit/fc79c60ef9ac87b489cee1a7f2fb7582c3f07f6e))
- reduce per-generation differential evolution work ([`10c6e7f`](https://github.com/jolars/basin/commit/10c6e7f0f66717857c66acf61e8ecb33bf895fbd))
- speed up symmetric Jacobi eigendecomposition ([`81aeb48`](https://github.com/jolars/basin/commit/81aeb481bfabbd77fd0729e92ddd47f4cbe6da61))
- exploit symmetry in `DenseMatrix::gram` ([`1c54d78`](https://github.com/jolars/basin/commit/1c54d7880711513ae4d8fb02d7eeae4c9923af8f))
- reduce Gauss-Newton normal equation overhead ([`a6dd1b9`](https://github.com/jolars/basin/commit/a6dd1b9dc75bf07fb2b40ab401de166b6c14225b))
- speed up small `TrustRegionReflective` solves ([`f6630cc`](https://github.com/jolars/basin/commit/f6630cc4722f241cffb0f98663cd143b2c2b6258))

## [4.0.0](https://github.com/jolars/basin/compare/v3.6.0...v4.0.0) (2026-12-04)

### Highlights

Basin 4.0 is a major release with many breaking changes. Review these changes before upgrading from Basin 3.x.

- **Box-constrained L-BFGS.** Switch to `Lbfgsb::new()` for problems with box bounds. Existing `Lbfgs::new()` calls may still compile while silently ignoring those bounds.
- **Progress records and evaluation budgets.** Use `current_record()` or `selected_record()` to read the point and its optional objective. Evaluation limits count callbacks by kind. Least-squares and nonlinear constraint callbacks now have separate budgets.
- **Saved runs.** Use `checkpoint-postcard` for the built-in checkpoint and snapshot file APIs. Open 3.x files with the Basin version that wrote them. Export the saved point to start a fresh run in 4.0.
- **Convergence settings.** Several solvers now stop on an absolute infinity-norm test for stationarity. Tolerance setters name the tests they control. Nelder–Mead removes best-cost change tolerances and checks the simplex size and cost spread by default.
- **Custom solvers and hooks.** Solver initialization and steps now update state in place. Custom line searches use a shared context for step bounds and evaluation accounting. Call `.into_local()` before registering hooks that capture thread-local data such as `Rc`.

See the [Basin 4.0 migration guide](https://github.com/jolars/basin/blob/main/web/src/guide/migrating-to-v4/index.md) for API replacements and upgrade examples.

### Breaking changes

- count nonlinear constraint evaluations separately ([`0d5e74c`](https://github.com/jolars/basin/commit/0d5e74cd9c6f4f93c4b22af935af1f3285c799d4))
- use authoritative counts in `cost_evals()` ([`f474e40`](https://github.com/jolars/basin/commit/f474e409cdf59e955c3d4f3f18506b1cb750635e))
- hide scratch storage in `TrustRegion` models ([`355dc0f`](https://github.com/jolars/basin/commit/355dc0f8d8eddeb32dc4ddec015c5e53d6be54fe))
- use `NormInfinity` for BFGS stationarity ([`4a5fb3b`](https://github.com/jolars/basin/commit/4a5fb3b5cd6ff52107ddf5dbb30bde7cf79645cc))
- name convergence setters after their tests ([`24c2997`](https://github.com/jolars/basin/commit/24c2997ba5c78895a9bdad8667b836ce3a2c6cd2))
- unify scalar root errors under `RootError` ([`89cfdeb`](https://github.com/jolars/basin/commit/89cfdeb8ece9b2820acedacf90c89750a537f9fb))
- require `State::publish_selection` ([`64b6554`](https://github.com/jolars/basin/commit/64b655437e7139194aa4d99b2a19aa23dbc3d30f))
- support clean stops during solver initialization ([`dd506f4`](https://github.com/jolars/basin/commit/dd506f4bdee9d9b554f82a34009d1df189ff747b))
- forward problem traits through shared references ([`0caf428`](https://github.com/jolars/basin/commit/0caf4287a962cd54cd7e7d67f48995ff4b54a219))
- make `Lbfgs` unconstrained by default ([`34fcc49`](https://github.com/jolars/basin/commit/34fcc493bb6b963169263512f4c2b7659a5ae89c))
- standardize absolute stationarity defaults ([`71c771e`](https://github.com/jolars/basin/commit/71c771e2be27944c312e421b74cf1db85491e9d8))
- set default stationarity tolerance for `ProjectedGradientDescent` ([`3b72076`](https://github.com/jolars/basin/commit/3b720763763c2aee13b5997eb6763fec7af6bf65))
- use gradient infinity norm by default in `GradientDescent` ([`c8a2dc8`](https://github.com/jolars/basin/commit/c8a2dc8e0cb3fd16cea538cc5631e812aa220482))
- use gradient infinity norm by default in `TrustRegion` ([`0205202`](https://github.com/jolars/basin/commit/02052020ca9b39cd6e1ac2c13332aec150af9772))
- expose Jacobian product evaluation accounting ([`840c69e`](https://github.com/jolars/basin/commit/840c69eb0b6754f181311cfb8c901c68e1214c62))
- consolidate the line search contract ([`2bfabd1`](https://github.com/jolars/basin/commit/2bfabd1695db4bca06004b6400da82be056a7a04))
- allow configured executors to move between threads ([`b15fb13`](https://github.com/jolars/basin/commit/b15fb13a303efc3034e5dc5ac7167383cebb9fb3))
- enforce evaluation budgets from problem counts ([`4a27bd4`](https://github.com/jolars/basin/commit/4a27bd419b96a434d4951d8eccb54e08684e27d3))
- step solvers in place ([`c5431eb`](https://github.com/jolars/basin/commit/c5431eb716709dcc2d426418e059c297bd09dc68)), refs [#140](https://github.com/jolars/basin/issues/140)
- make evaluation buffer reuse automatic ([`c900e57`](https://github.com/jolars/basin/commit/c900e574232cbffe22af5ae8f1244180927e6a71))
- make threaded finite differences opt-in ([`93ff7e2`](https://github.com/jolars/basin/commit/93ff7e2a188d735095a18f6f9ec599ff9ffbe213))
- default to square finite-difference Hessians ([`d938089`](https://github.com/jolars/basin/commit/d9380890ccae828f144a129bdfeb806543ccd5a9))
- remove Nelder-Mead cost-change tolerances ([`c02a9e9`](https://github.com/jolars/basin/commit/c02a9e9fbf541b6a60457ab0b9282936bce7c82f)), closes [#146](https://github.com/jolars/basin/issues/146)
- make solver batch evaluation opt-in ([`a01c1b6`](https://github.com/jolars/basin/commit/a01c1b657abb86bcb1f6cd9f4cf0b4cd605ae41d))
- make checked records the progress API ([`55443f9`](https://github.com/jolars/basin/commit/55443f97fca7792c32977389bc4a84f59dc5afca))
- rename checkpoints and state snapshots ([`c3946d7`](https://github.com/jolars/basin/commit/c3946d7aa20a0749c2088f134a2556a15d741d49))
- split Serde support from Postcard checkpoint files ([`e731fe1`](https://github.com/jolars/basin/commit/e731fe132e93a304f072682b6b1f56e8086bbb47))

### Features

- support scoped hooks and solver-aware stops ([`186bc83`](https://github.com/jolars/basin/commit/186bc83eaf41940fb34f0acad2cb3f49802b6570))
- count nonlinear constraint evaluations separately ([`0d5e74c`](https://github.com/jolars/basin/commit/0d5e74cd9c6f4f93c4b22af935af1f3285c799d4))
- return progress on opt-in callback stops ([`3ccc688`](https://github.com/jolars/basin/commit/3ccc6889272318496e71859886d74b6023ef3eb0))
- support clean stops during solver initialization ([`dd506f4`](https://github.com/jolars/basin/commit/dd506f4bdee9d9b554f82a34009d1df189ff747b))
- forward problem traits through shared references ([`0caf428`](https://github.com/jolars/basin/commit/0caf4287a962cd54cd7e7d67f48995ff4b54a219))
- make `Lbfgs` unconstrained by default ([`34fcc49`](https://github.com/jolars/basin/commit/34fcc493bb6b963169263512f4c2b7659a5ae89c))
- standardize absolute stationarity defaults ([`71c771e`](https://github.com/jolars/basin/commit/71c771e2be27944c312e421b74cf1db85491e9d8))
- set default stationarity tolerance for `ProjectedGradientDescent` ([`3b72076`](https://github.com/jolars/basin/commit/3b720763763c2aee13b5997eb6763fec7af6bf65))
- use gradient infinity norm by default in `GradientDescent` ([`c8a2dc8`](https://github.com/jolars/basin/commit/c8a2dc8e0cb3fd16cea538cc5631e812aa220482))
- use gradient infinity norm by default in `TrustRegion` ([`0205202`](https://github.com/jolars/basin/commit/02052020ca9b39cd6e1ac2c13332aec150af9772))
- unify stationarity defaults for `Bfgs`, `Lbfgs`, and `NonlinearCg` ([`12bea64`](https://github.com/jolars/basin/commit/12bea64abe80e9ac5d401387fab7b0f822b443d8))
- add default stationarity thresholds to unbounded `Lbfgs` ([`d257964`](https://github.com/jolars/basin/commit/d2579646d9c7d0831e1ebd1e185cdbd6aa263d87))
- add default stationarity thresholds to `Bfgs` ([`7173a4e`](https://github.com/jolars/basin/commit/7173a4e081600825d8bda568ee9bb28609d18485))
- add solver-aware stopping hooks ([`a89283f`](https://github.com/jolars/basin/commit/a89283fdfa2afea0080df3a78833a4f7e55b4046))
- let line-search wrappers restrict step bounds ([`b0d3078`](https://github.com/jolars/basin/commit/b0d3078d9d88ccf16bd5335d5f55428c2a471d7f))
- expose Jacobian product evaluation accounting ([`840c69e`](https://github.com/jolars/basin/commit/840c69eb0b6754f181311cfb8c901c68e1214c62))
- consolidate the line search contract ([`2bfabd1`](https://github.com/jolars/basin/commit/2bfabd1695db4bca06004b6400da82be056a7a04))
- allow configured executors to move between threads ([`b15fb13`](https://github.com/jolars/basin/commit/b15fb13a303efc3034e5dc5ac7167383cebb9fb3))
- enforce evaluation budgets from problem counts ([`4a27bd4`](https://github.com/jolars/basin/commit/4a27bd419b96a434d4951d8eccb54e08684e27d3))
- step solvers in place ([`c5431eb`](https://github.com/jolars/basin/commit/c5431eb716709dcc2d426418e059c297bd09dc68)), refs [#140](https://github.com/jolars/basin/issues/140)
- add Ask AI to the Basin docs ([`a026ab3`](https://github.com/jolars/basin/commit/a026ab390a4291443480af2fa08ee116ac0308ed))
- make evaluation buffer reuse automatic ([`c900e57`](https://github.com/jolars/basin/commit/c900e574232cbffe22af5ae8f1244180927e6a71))
- make threaded finite differences opt-in ([`93ff7e2`](https://github.com/jolars/basin/commit/93ff7e2a188d735095a18f6f9ec599ff9ffbe213))
- default to square finite-difference Hessians ([`d938089`](https://github.com/jolars/basin/commit/d9380890ccae828f144a129bdfeb806543ccd5a9))
- make solver batch evaluation opt-in ([`a01c1b6`](https://github.com/jolars/basin/commit/a01c1b657abb86bcb1f6cd9f4cf0b4cd605ae41d))
- make checked records the progress API ([`55443f9`](https://github.com/jolars/basin/commit/55443f97fca7792c32977389bc4a84f59dc5afca))
- rename checkpoints and state snapshots ([`c3946d7`](https://github.com/jolars/basin/commit/c3946d7aa20a0749c2088f134a2556a15d741d49))
- split Serde support from Postcard checkpoint files ([`e731fe1`](https://github.com/jolars/basin/commit/e731fe132e93a304f072682b6b1f56e8086bbb47))

### Bug Fixes

- handle missing inner objectives in `BasinHopping` ([`1aead47`](https://github.com/jolars/basin/commit/1aead47e86fecc1be858a46bcec7446fa1bb2a73))
- preserve curvature search for `MoreSorensen` ([`cf0cb4a`](https://github.com/jolars/basin/commit/cf0cb4aba50638320e5e65e57f2e17a21ad142ab))
- return usable line-search results on exhaustion ([`ae36f0f`](https://github.com/jolars/basin/commit/ae36f0fdb0d557ce071a852b375f17a7fd895e0e))
- preserve small projected gradients in convergence checks ([`7c52409`](https://github.com/jolars/basin/commit/7c52409845f9122442a3fb9e9d73a0bfe2f09b64))
- remove Nelder-Mead cost-change tolerances ([`c02a9e9`](https://github.com/jolars/basin/commit/c02a9e9fbf541b6a60457ab0b9282936bce7c82f)), closes [#146](https://github.com/jolars/basin/issues/146)
- require checked state record readers ([`b5ba11c`](https://github.com/jolars/basin/commit/b5ba11c2250f7bb4035a3e776727faacd76908ce))

### Performance Improvements

- use LAPACK SVD for `ndarray-blas` in `TrustRegionReflective` ([`90f3dae`](https://github.com/jolars/basin/commit/90f3daed61dc4dba567bd963a688a7b23a209d88))
- add opt-in parallel SVD to `TrustRegionReflective` ([`6ece89f`](https://github.com/jolars/basin/commit/6ece89f28049d9c00b1550cbd7721b59fea1d118))
- compress tall `TrustRegionReflective` models with QR ([`1527c50`](https://github.com/jolars/basin/commit/1527c503f717d36475919b5773e484daba0b5480))
- reduce Jacobi SVD column normalization cost ([`3e11517`](https://github.com/jolars/basin/commit/3e11517871d7461c91fa0d5b87879b8b6b2aa88b))
- use LAPACK thin SVD in `TrustRegionReflective` ([`a2d65c1`](https://github.com/jolars/basin/commit/a2d65c17460a37595b448e7d7944113abb1b1243))
- use nalgebra thin SVD in `TrustRegionReflective` ([`c235e3f`](https://github.com/jolars/basin/commit/c235e3fd9dfea888affeb9ed0b308fea85dcbf31))
- speed up the portable Jacobi SVD ([`87d78bf`](https://github.com/jolars/basin/commit/87d78bfeea7afbd4ba2878ef558064f997d5373a))
- use faer thin SVD in `TrustRegionReflective` ([`410878c`](https://github.com/jolars/basin/commit/410878cb7203a5b5a8e4e5e263a6590168381819))
- validate COBYLA constraint layouts in place ([`fbc1517`](https://github.com/jolars/basin/commit/fbc151701cf4dd8f8c04e144d269e90481a62a0e))
- reduce COBYLA and SLSQP bookkeeping overhead ([`fbd5c17`](https://github.com/jolars/basin/commit/fbd5c17d2adcd9836b43c38732284271024d2873))
- reduce COBYLA and SLSQP constraint overhead ([`3c7247f`](https://github.com/jolars/basin/commit/3c7247fc2dfc7fb0718d51893f7d43885eb333a1))
- write backtracking retries in one pass ([`b6ccf77`](https://github.com/jolars/basin/commit/b6ccf77f1b7ef962190a85afc0d7023929f45858))
- reuse accepted backtracking costs ([`e7d97cc`](https://github.com/jolars/basin/commit/e7d97cc919b95f07615266dffca974dbb178abab))

## [3.6.0](https://github.com/jolars/basin/compare/v3.5.0...v3.6.0) (2026-11-24)

### Features

- add `checkpoint-postcard` compatibility feature ([`00b4aa9`](https://github.com/jolars/basin/commit/00b4aa907298d3bf9e1b9219a68b4e88595ca15c))
- configure bounded CMA-ES eigen refresh ([`8c86735`](https://github.com/jolars/basin/commit/8c86735992e36d93acb3e57532532d80b05374ac))
- support square finite-difference Hessians on dynamic backends ([`ca37cc2`](https://github.com/jolars/basin/commit/ca37cc23b188f69106e9cb0889644b8163413813))
- handle missing optimization incumbents ([`4f99923`](https://github.com/jolars/basin/commit/4f99923a02f8fd6eb2a160459ea39ed82eca58a4))
- add matrix entry access for native arrays ([`3653886`](https://github.com/jolars/basin/commit/36538861e6d6d8722e950b79fab076b0806d0536))
- build finite-difference Jacobians for native arrays ([`da31ccf`](https://github.com/jolars/basin/commit/da31ccf690d278140cd080293563d8664bbf6db0))
- support native arrays in dense solvers ([`e0d9346`](https://github.com/jolars/basin/commit/e0d934666f4e56e446e25ccb420a08a52de48bd3))
- expose checked incumbent records on executor results ([`0182f9c`](https://github.com/jolars/basin/commit/0182f9cbddeec68ef9602271bc62c7718dfa6de4))

### Bug Fixes

- safeguard Brent and More-Thuente trial points ([`2343a98`](https://github.com/jolars/basin/commit/2343a9814e23165f785ca8764aadb98f05c6a631)), refs [#141](https://github.com/jolars/basin/issues/141)

### Performance Improvements

- reduce overhead on small optimization runs ([`e827543`](https://github.com/jolars/basin/commit/e82754353b2140ca9d777d22e0ae0b983c19a4f9)), refs [#140](https://github.com/jolars/basin/issues/140)

## [3.5.0](https://github.com/jolars/basin/compare/v3.4.0...v3.5.0) (2026-11-23)

### Features

- support native arrays in vector solvers ([`8a3d8cb`](https://github.com/jolars/basin/commit/8a3d8cb70e5aeabfaf0e206d1058dbb3672ec19a))
- support `f32` in unbounded finite differences ([`18fb3da`](https://github.com/jolars/basin/commit/18fb3da99bd660b97014fd9e8014aa7b80c242f7))
- support square finite-difference Hessians ([`8397bc8`](https://github.com/jolars/basin/commit/8397bc84c4ea0fe8f0c8de504b3694115afd5472))
- support runtime-length residuals with fixed nalgebra parameters ([`c615710`](https://github.com/jolars/basin/commit/c615710c42a0818ea50f59b41091d98da0098ec5))
- support rectangular least squares with fixed-size nalgebra vectors ([`20f7d9a`](https://github.com/jolars/basin/commit/20f7d9accece1f02715d84500dbe945e8e2288d0))
- support fixed-size nalgebra types in dense solvers ([`1072fb0`](https://github.com/jolars/basin/commit/1072fb051972c35a2a7139a077b43505974c7118))

### Bug Fixes

- expand rounded-away More-Thuente trials ([`6434dc7`](https://github.com/jolars/basin/commit/6434dc7d45cc969c841563de0d64e5eacabd9488))

### Performance Improvements

- reuse accepted line-search evaluations in BFGS ([`976ee06`](https://github.com/jolars/basin/commit/976ee062fe1507ebed951c4c07556e7a8ef5328c))
- keep fixed-size nalgebra Cholesky scratch inline ([`e27289a`](https://github.com/jolars/basin/commit/e27289a3f59ee35b145e7f39be1857b436dee7c8))
- speed up nonlinear conjugate gradient ([`13fc45a`](https://github.com/jolars/basin/commit/13fc45a0cd71f806a20771fb5462862810a80a27))

## [3.4.0](https://github.com/jolars/basin/compare/v3.3.0...v3.4.0) (2026-11-19)

### Features

- add least-squares trust-region mode ([`28ad077`](https://github.com/jolars/basin/commit/28ad0777eac3a2ff3497cd22cb7e0a03690ff920))

### Bug Fixes

- stop on rounded least-squares trust-region steps ([`58f78ea`](https://github.com/jolars/basin/commit/58f78ea5d90356e363285e2d7395cfff735dcdc3))

### Performance Improvements

- streamline Nelder-Mead vector updates ([`13bd5bb`](https://github.com/jolars/basin/commit/13bd5bb066c8f2f44f93f9740398fd78c9cc2037))
- add BFGS competitor benchmark to docs ([`89c4aa8`](https://github.com/jolars/basin/commit/89c4aa8edd061e58bbdcb59a2a93428a7c3d4ea5))
- remove forward Hessian probe barriers ([`41efd1f`](https://github.com/jolars/basin/commit/41efd1f252860187f7b5741c2dc111b25f1dfe5f))

## [3.3.0](https://github.com/jolars/basin/compare/v3.2.0...v3.3.0) (2026-11-06)

### Features

- add TNC solver and parameter transforms (#129) ([`ac7ea46`](https://github.com/jolars/basin/commit/ac7ea461dd6c0048eccb598e6d20fa7c20cf3485))

### Performance Improvements

- reduce solver overhead and add opt-in L-BFGS-B strategies (#132) ([`8e131e5`](https://github.com/jolars/basin/commit/8e131e5ce9bfab2da4a03d59c20f14e60296d395))

## [3.2.0](https://github.com/jolars/basin/compare/v3.1.0...v3.2.0) (2026-11-02)

### Features

- add periodic CMA-ES eigen refresh ([`c89cdc0`](https://github.com/jolars/basin/commit/c89cdc0bfc7f4d6b5a7430b728e37f94ef2ba93e))
- reuse in-place evaluation buffers ([`9041b90`](https://github.com/jolars/basin/commit/9041b900d7e6b6f79f996d3b63e355c4834d49a5))
- add in-place fused evaluations ([`ca87838`](https://github.com/jolars/basin/commit/ca8783820c9413a4101178271d192dab3aecc529))
- add in-place derivative evaluation ([`70b400a`](https://github.com/jolars/basin/commit/70b400ab9151e212a6ba73e8e2138cccf3822d2c))
- add in-place residual evaluation ([`bdf5c24`](https://github.com/jolars/basin/commit/bdf5c245914c77da577280b207515bb6d5d45506))

### Bug Fixes

- **ci:** skip unavailable GSL manual link ([`54ea946`](https://github.com/jolars/basin/commit/54ea946defa10dc70529d245d689cc8474c4c0d0))

### Performance Improvements

- reuse HVP probe and gradient buffers ([`f0867a9`](https://github.com/jolars/basin/commit/f0867a950a1e3b090401527c9e9d8e232cc6f7e3))
- reduce finite-difference gradient staging ([`6f2ebe3`](https://github.com/jolars/basin/commit/6f2ebe32f92e6d0d8534f39551e80dbbd1b15878))
- use scalar probes for bounded gradients ([`1d5c7f6`](https://github.com/jolars/basin/commit/1d5c7f6281c9297d21c57c6fca3f781dd0e1ec63))
- remove redundant Hessian assembly storage ([`9d5085b`](https://github.com/jolars/basin/commit/9d5085b8046d281662fbb88415cf9ada282f3c85))
- reuse base costs in fused finite differences ([`7b59808`](https://github.com/jolars/basin/commit/7b5980840a3b896cd787bf28a3565816eeca1572))
- avoid redundant Jacobian residual evaluations ([`b44bed3`](https://github.com/jolars/basin/commit/b44bed318c3468f3bcac9e7b592e3255aad8d5a2))

## [3.1.0](https://github.com/jolars/basin/compare/v3.0.0...v3.1.0) (2026-10-26)

### Features

- **solvers:** add bisection root solver ([`9263b7c`](https://github.com/jolars/basin/commit/9263b7c4f1ba05643bdbc77990fb91ed9ae0aded))
- **web:** publish LM and COBYLA benchmark traces ([`c7d4209`](https://github.com/jolars/basin/commit/c7d42098835f3c9eeaa798280de1a7fde1e74f95))

### Bug Fixes

- **deps:** patch undici denial of service ([`275cc1a`](https://github.com/jolars/basin/commit/275cc1a7e3c2aaae538755b924f2f7d07a6dff5f))
- **ci:** avoid GNU link checker rate limits ([`11a357a`](https://github.com/jolars/basin/commit/11a357a348dfe1d6979fd7ac8d5e2f1d95008c6a))
- **web:** parse documentation search content safely ([`de14c9e`](https://github.com/jolars/basin/commit/de14c9ebcf2f5f64f5ddf4759a9521384cafa552))
- **ci:** restrict default workflow token permissions ([`020db58`](https://github.com/jolars/basin/commit/020db58dd235b8be2faab2674b73b4532ae0c975))
- **ci:** quote the L-BFGS-B test command ([`a4bc3ea`](https://github.com/jolars/basin/commit/a4bc3ea8eb5b086f07ae52793655276ad8a289e5))

### Performance Improvements

- speed up NEWUOA Hessian and origin updates ([`58b7c7e`](https://github.com/jolars/basin/commit/58b7c7efffe540de571cbdb2b2d620d9b1ad79c3))
- reduce NEWUOA model maintenance overhead ([`1f498e1`](https://github.com/jolars/basin/commit/1f498e1ffe509355ebc21219728577340da87700))
- reduce Nelder-Mead iteration overhead ([`f6bddec`](https://github.com/jolars/basin/commit/f6bddec8189338835956cb042d9b221aa401fc4f))
- reduce QR factorization and solve overhead ([`fddd5b1`](https://github.com/jolars/basin/commit/fddd5b1f42f01cb1c0ffa87c87767ea88c13e712))
- **slsqp:** reduce QR and allocation overhead ([`b421caa`](https://github.com/jolars/basin/commit/b421caaca9359edb5368fc986a8feb5816af3538))

## [3.0.0](https://github.com/jolars/basin/compare/v2.0.0...v3.0.0) (2026-10-20)

Unfortunately, I have realized that the changes to constraints API in Basin 2.0 are much less ergonomic and have decided to switch back to the simpler approach of 1.x. I apologize to anyone who has already migrated, but hope that you find the new (old) API more pleasant to use. In short:

- Make constraint declarations optional. `CostFunction`, `Residual`, and constraint callbacks no longer require a declaration. Unconstrained solvers ignore declared constraints, while constrained solvers continue to validate complete sets and reject unsupported blocks.
- Rename the `ProblemConstraints` trait to `Constraints` and the `Constraints` data container to `ConstraintSet`. Rename the associated type to `Set` and the getter to `constraints`. `Constrained::new` accepts plain objectives and uses its supplied set as the complete declaration.

See the [Basin 3.0 migration guide](web/src/guide/migrating-to-v3/index.md) for more details.

### Breaking changes

- make constraint declarations optional ([`4e3326e`](https://github.com/jolars/basin/commit/4e3326ec0dc2599204ff44b37280b8ecc92d05aa))

### Features

- make constraint declarations optional ([`4e3326e`](https://github.com/jolars/basin/commit/4e3326ec0dc2599204ff44b37280b8ecc92d05aa))

### Bug Fixes

- **dev:** keep `pnpm` managed by Nix ([`52e7884`](https://github.com/jolars/basin/commit/52e7884b74fbc5efa576db3f68c2858a659c6759))

## [2.0.0](https://github.com/jolars/basin/compare/v1.15.1...v2.0.0) (2026-10-19)

### Highlights

Basin 2.0 revises the core API and removes interfaces deprecated in 1.x, and has introduced a large number of breaking changes. The [migration guide](https://basin.rs/guide/migrating-to-v2/) covers the upgrade.

Your objective and residual types now need to implement `ProblemConstraints`, even for unconstrained problems. A typed constraint set replaces the old constraint traits. Solvers now keep their own models, history, and workspace, while shared progress states replace the algorithm-specific state types.

Numerical tolerances now belong on the solver, and execution limits belong on the executor. `TerminationCriterion` and `terminate_on` have been removed. Results now carry a structured termination report, so result handling, observers, and custom solvers need updating. State counters also report individual evaluation categories, which may change how you set evaluation budgets.

Some solver names and defaults have changed too. `Trf` is now `BoundedLevenbergMarquardt`. Nelder-Mead enables simplex convergence by default, bounded `f64` L-BFGS uses new stopping defaults, and LM uses trust-region damping.

No features are enabled by default, so you need to add `problems` if you use the test functions. Backend aliases also now select the newest supported version (rather than a frozen one). If you pick `nalgebra` you now get Nalgebra 0.35, which requires Rust 1.89; the other supported features still work with Rust 1.87.

Many public records and enums are now non-exhaustive to allow future additions. Use constructors or builders for records, and a fallback arm when matching enums.

Saved runs also need attention. Basin 1.x exact checkpoints cannot be resumed in 2.0, and the legacy bincode readers have been removed. Export parameters from the old application and start a fresh run when upgrading.

### Breaking changes

- compact constraint-violation reports ([`1ae01c8`](https://github.com/jolars/basin/commit/1ae01c81633cce06d5ab947eebe01444e8f53ded))
- add typed constraint-violation reports ([`c3cccb7`](https://github.com/jolars/basin/commit/c3cccb7b81cd9b6cd1e2850bf86492363b022a22))
- make state shape errors non-exhaustive ([`32fffb6`](https://github.com/jolars/basin/commit/32fffb680080e3bc62975194e445f5e1e7ae633d))
- make line-search configurations non-exhaustive ([`ec8efbc`](https://github.com/jolars/basin/commit/ec8efbc06f7b3cc2dae3e4be332a8c22c8923349))
- make stopping records non-exhaustive ([`088ed78`](https://github.com/jolars/basin/commit/088ed78455c5c0e99c2553e048b1849877373d36))
- make solver publications non-exhaustive ([`77697ef`](https://github.com/jolars/basin/commit/77697ef570954ab8e23b9e1fdfe1df8ab3ea6231))
- make results and diagnostics non-exhaustive ([`d5fd2de`](https://github.com/jolars/basin/commit/d5fd2de91b5cd96ea51ecee2678682b38440327f))
- make `EvalCounts` non-exhaustive ([`59a0306`](https://github.com/jolars/basin/commit/59a0306e2c43b72ff335c7653457cd4e8b346a54))
- rename `Trf` to `BoundedLevenbergMarquardt` ([`75c4476`](https://github.com/jolars/basin/commit/75c4476763b963520a0cca5348286111cf93eca7))
- default LM to trust-region damping ([`056d844`](https://github.com/jolars/basin/commit/056d84412e4214635385638eb2f720ba7b97d16a))
- unify problem-side constraint declarations ([`6cb52d8`](https://github.com/jolars/basin/commit/6cb52d8fe37311bb2e8425215b77ed5456c4a4a3))
- adopt tested L-BFGS-B stopping defaults ([`5172776`](https://github.com/jolars/basin/commit/51727767e19034ce0bf8ae572a6f1d76e9fe6220)), refs [#109](https://github.com/jolars/basin/issues/109)
- enable paired Nelder-Mead convergence defaults ([`955d0dd`](https://github.com/jolars/basin/commit/955d0dda820bec5f8e5b09f1cebd92c5462ae02f)), refs [#109](https://github.com/jolars/basin/issues/109)
- add structured termination reports ([`c7f2869`](https://github.com/jolars/basin/commit/c7f28691bd711558fe97f1f512e8814fa1fec8c5))
- remove criterion compatibility bridges ([`a759b7c`](https://github.com/jolars/basin/commit/a759b7c835a98cfd53359acbea8bd0cabd8e32d6))
- remove legacy inner gradient stops ([`ad3fbdc`](https://github.com/jolars/basin/commit/ad3fbdc83de030b9d545bfaa2b61dce8f03ec45b))
- **state:** migrate solvers to shared progress ([`878a4b7`](https://github.com/jolars/basin/commit/878a4b7ed4b08dff31c041ae1e3d9526e11fa52d))
- make the `problems` feature opt-in ([`9485f01`](https://github.com/jolars/basin/commit/9485f01e0c0dddcee0bf8656628080982e0b54b4))
- **termination:** remove legacy criterion API ([`b9380fd`](https://github.com/jolars/basin/commit/b9380fd471f7a9cd3f946ee014f238868869ffda))
- **checkpoint:** remove legacy checkpoint formats ([`192426d`](https://github.com/jolars/basin/commit/192426df9d0fc3a864fcc33a796051e570c044ea))

### Features

- add configurable BFGS inverse Hessian seeds ([`cd3dc0e`](https://github.com/jolars/basin/commit/cd3dc0e57fd8965eb422e66242396a64b6adadd5))
- add Nelder-Mead cost standard deviation check ([`fa90199`](https://github.com/jolars/basin/commit/fa9019979b55f8d924715cdb273190441613d96e))
- add typed constraint-violation reports ([`c3cccb7`](https://github.com/jolars/basin/commit/c3cccb7b81cd9b6cd1e2850bf86492363b022a22))
- make state shape errors non-exhaustive ([`32fffb6`](https://github.com/jolars/basin/commit/32fffb680080e3bc62975194e445f5e1e7ae633d))
- make line-search configurations non-exhaustive ([`ec8efbc`](https://github.com/jolars/basin/commit/ec8efbc06f7b3cc2dae3e4be332a8c22c8923349))
- make stopping records non-exhaustive ([`088ed78`](https://github.com/jolars/basin/commit/088ed78455c5c0e99c2553e048b1849877373d36))
- make solver publications non-exhaustive ([`77697ef`](https://github.com/jolars/basin/commit/77697ef570954ab8e23b9e1fdfe1df8ab3ea6231))
- make results and diagnostics non-exhaustive ([`d5fd2de`](https://github.com/jolars/basin/commit/d5fd2de91b5cd96ea51ecee2678682b38440327f))
- default LM to trust-region damping ([`056d844`](https://github.com/jolars/basin/commit/056d84412e4214635385638eb2f720ba7b97d16a))
- unify problem-side constraint declarations ([`6cb52d8`](https://github.com/jolars/basin/commit/6cb52d8fe37311bb2e8425215b77ed5456c4a4a3))
- adopt tested L-BFGS-B stopping defaults ([`5172776`](https://github.com/jolars/basin/commit/51727767e19034ce0bf8ae572a6f1d76e9fe6220)), refs [#109](https://github.com/jolars/basin/issues/109)
- enable paired Nelder-Mead convergence defaults ([`955d0dd`](https://github.com/jolars/basin/commit/955d0dda820bec5f8e5b09f1cebd92c5462ae02f)), refs [#109](https://github.com/jolars/basin/issues/109)
- **web:** negotiate markdown for agents ([`3def87b`](https://github.com/jolars/basin/commit/3def87bba49eaad6a69e95bdc07c56bc6c8938fd))
- add structured termination reports ([`c7f2869`](https://github.com/jolars/basin/commit/c7f28691bd711558fe97f1f512e8814fa1fec8c5))
- make backend aliases track latest versions ([`934bd0f`](https://github.com/jolars/basin/commit/934bd0fce8f5d7b786cd8aae85bafb38fcac4760))
- **observer:** expose solver diagnostics to observers ([`f57be9c`](https://github.com/jolars/basin/commit/f57be9ce943cebbec20e444e4787fb2c1a1ba4d7))
- make the `problems` feature opt-in ([`9485f01`](https://github.com/jolars/basin/commit/9485f01e0c0dddcee0bf8656628080982e0b54b4))

### Bug Fixes

- prepare Basin 2.0 release handoff ([`7a59b97`](https://github.com/jolars/basin/commit/7a59b97ee4a7d0a5017e66381ac5ee659b5a28a7))
- preserve convergence at extreme scales ([`8f60a22`](https://github.com/jolars/basin/commit/8f60a2215e630346440633231fb6c153938c6183))
- harden convergence and expose solver diagnostics ([`39983b0`](https://github.com/jolars/basin/commit/39983b039d95a92c75f24655d975ea6359e6bba4)), refs [#109](https://github.com/jolars/basin/issues/109)
- stop non-finite legacy TRF models (#116) ([`8d0b22a`](https://github.com/jolars/basin/commit/8d0b22afaaf80e3ffe2b421d8ed85677c093035f))
- **web:** update vulnerable transitive dependencies ([`4e72a4a`](https://github.com/jolars/basin/commit/4e72a4a07e3ec7e0dad6c7e25319670ad2fd4f49))
- **web:** complete SvelteKit 3 migration ([`0e08ac0`](https://github.com/jolars/basin/commit/0e08ac00248d40f402100726d3a86c46831f1452))
- invalidate convergence caches after steps ([`5303d67`](https://github.com/jolars/basin/commit/5303d6705aada3f179b4802a75cb103f7c8b665e))

### Performance Improvements

- compact constraint-violation reports ([`1ae01c8`](https://github.com/jolars/basin/commit/1ae01c81633cce06d5ab947eebe01444e8f53ded))

## [1.15.1](https://github.com/jolars/basin/compare/v1.15.0...v1.15.1) (2026-09-29)

### Bug Fixes
- skip change tolerances after rejected steps ([`093090c`](https://github.com/jolars/basin/commit/093090c1346ec2a816c9a12eb59a1b4c1e7a6134)), fixes [#108](https://github.com/jolars/basin/issues/108)
- reject false trust-region convergence ([`a6cab59`](https://github.com/jolars/basin/commit/a6cab59c7e27a3da61af078f773889115233d4db)), fixes [#107](https://github.com/jolars/basin/issues/107)

## [1.15.0](https://github.com/jolars/basin/compare/v1.14.0...v1.15.0) (2026-09-28)

### Features
- expose native convergence diagnostics ([`f762016`](https://github.com/jolars/basin/commit/f762016d1ff946019376dfb4e5b30fc9ecae71e9))
- expand differential evolution ([`7ad8d84`](https://github.com/jolars/basin/commit/7ad8d84904bc14d2bc2516fba756b42dd60aa751))
- **checkpoint:** migrate writes to postcard ([`e90a94f`](https://github.com/jolars/basin/commit/e90a94f7b5fbb13b89c1ac1b956fdbf04df9d17c))

### Bug Fixes
- report numerical stagnation in full TRF ([`1398037`](https://github.com/jolars/basin/commit/13980375ac3f5683ca25c182201345aeeabb2efe))
- preserve all enabled backend versions ([`21c3e21`](https://github.com/jolars/basin/commit/21c3e2150d6b110aa310ca8e2b0e01ad3df5e93b))

## [1.14.0](https://github.com/jolars/basin/compare/v1.13.1...v1.14.0) (2026-09-22)

### Features
- add original DIRECT solver ([`3b5d90d`](https://github.com/jolars/basin/commit/3b5d90dad78c73f03eba59d32918ec924d753b05))
- add Polak-Ribiere+ conjugate gradient update ([`92e2337`](https://github.com/jolars/basin/commit/92e23377fefea32040df9b675b4f7bd1690ebe2c))
- add nonlinear conjugate gradient ([`3b296d5`](https://github.com/jolars/basin/commit/3b296d5c103de94db8f631c9351bbf399170f41f))
- add robust nonlinear least squares ([`298e671`](https://github.com/jolars/basin/commit/298e671886b8e1ff8caa8b37e772bdb41208488d))

## [1.13.1](https://github.com/jolars/basin/compare/v1.13.0...v1.13.1) (2026-09-19)

### Bug Fixes
- prevent BOBYQA panic at box corners ([`dae8bed`](https://github.com/jolars/basin/commit/dae8bedef19ec732e122fdf127d64c8457cd260e)), fixes [#100](https://github.com/jolars/basin/issues/100)

## [1.13.0](https://github.com/jolars/basin/compare/v1.12.0...v1.13.0) (2026-09-18)

### Features
- add dense trust-region-reflective least squares ([`86cc0d6`](https://github.com/jolars/basin/commit/86cc0d6084feda7fdc5f0383409608128a2baa4e))

### Performance Improvements
- reduce L-BFGS-B iteration overhead ([`c16a963`](https://github.com/jolars/basin/commit/c16a963db1a8513d1871aa66cfdbf493d8975272))
- batch L-BFGS-B history products ([`cf58a90`](https://github.com/jolars/basin/commit/cf58a90dff20da68dc32329a63f9fb1efd74444d))
- speed up L-BFGS-B kernels ([`3cc7d41`](https://github.com/jolars/basin/commit/3cc7d4110b5cdbfe1194bb93f391610cf264609f))
- reduce L-BFGS-B history overhead ([`496d95d`](https://github.com/jolars/basin/commit/496d95d7537334947a1b34304773bd63feaa1288))

## [1.12.0](https://github.com/jolars/basin/compare/v1.11.0...v1.12.0) (2026-09-16)

### Features
- expand scalar roots and bracketing ([`4eaf902`](https://github.com/jolars/basin/commit/4eaf9028bd12123f74ff9044166ca69be3aeccfa))
- add gradient and Jacobian checkers ([`e308ce7`](https://github.com/jolars/basin/commit/e308ce70253a854109e8dba19044e9627d08bb69))
- add `Slsqp` and bounded finite differences ([`2e9ed82`](https://github.com/jolars/basin/commit/2e9ed822e171d96f8b63fd82eed78ed6a014d0dc))
- add opt-in state capabilities ([`a731623`](https://github.com/jolars/basin/commit/a7316237579492b4bfc1f68314587fe2fe5dae87))
- add configurable forcing to `Steihaug` ([`aa7e842`](https://github.com/jolars/basin/commit/aa7e8424a912bbfecafb4e3ee46d83170bf0abdb))
- add shared point and first-order progress states ([`5e5504c`](https://github.com/jolars/basin/commit/5e5504c05dac23014890d24554296dacd1dd382c))
- add owned checkpoint and result extraction ([`a055377`](https://github.com/jolars/basin/commit/a0553771bf1e73e33026ceed9a85e0ef2f829afc))

### Bug Fixes
- reject directional probes that need projection ([`2ea1c47`](https://github.com/jolars/basin/commit/2ea1c47f75c0eb31e66f73ac77309d8072d79b85))
- separate SLSQP feasibility from convergence ([`9d2b170`](https://github.com/jolars/basin/commit/9d2b170bed5876d1b8bd4f6f105919f9b0151509))
- preserve numeric casts for `TerminationReason` ([`79b4f61`](https://github.com/jolars/basin/commit/79b4f61ee9e56d8714bbd7779f5e81f3682c59bf))

### Performance Improvements
- streamline SLSQP small kernels ([`6113e89`](https://github.com/jolars/basin/commit/6113e89062d2e3c7669bd16b4532fc7cc5cf3f6e))
- reuse SLSQP workspaces ([`1ccfd49`](https://github.com/jolars/basin/commit/1ccfd49086c499427c747e83bf03d87b6f0226c0))
- reduce SLSQP temporary allocations ([`a8c166c`](https://github.com/jolars/basin/commit/a8c166ca7b731ad147cbee1cc1f6e1db6fadf564))
- reuse gradient descent line-search evaluations ([`a58dc97`](https://github.com/jolars/basin/commit/a58dc97015c3780c3d46485067c002e42f8cab44))

## [1.11.0](https://github.com/jolars/basin/compare/v1.10.0...v1.11.0) (2026-09-11)

### Features
- add full-form nonlinear constraints ([`49df7ce`](https://github.com/jolars/basin/commit/49df7ce37408eb6c125303193696eee637a2bf30))
- add optional LM trust-radius convergence ([`d2b6d84`](https://github.com/jolars/basin/commit/d2b6d8417ecf294319ff9fd496c2fca925103d0c))
- stop LM on numerical no-progress ([`16c12c6`](https://github.com/jolars/basin/commit/16c12c6d698465bcde052ae1eb9e09845c1d4bf0))
- make LM damping configurable ([`5ae5463`](https://github.com/jolars/basin/commit/5ae54633ba7e89a131c670ff3d6a2cb0c445f432))
- move convergence settings onto solvers ([`fdf08ca`](https://github.com/jolars/basin/commit/fdf08cadd6b3daf2d86d585435215c4474353c7e))

### Bug Fixes
- harden LM stopping arithmetic ([`25d1b04`](https://github.com/jolars/basin/commit/25d1b04fc2386bd3a08b75fb8667c1d3d30c88fa))

### Performance Improvements
- **nelder-mead:** eliminate projected bound-vector clones (#95) ([`ad4ef87`](https://github.com/jolars/basin/commit/ad4ef87ee879df65b7a9ce9b9c3baf60e6470089))
- **cobyla:** share signed and absolute dot reductions ([`b742f0c`](https://github.com/jolars/basin/commit/b742f0cba1be3b431fb99257f37d1362fb040b62))
- **cobyla:** reuse trial buffers ([`d80a05a`](https://github.com/jolars/basin/commit/d80a05aadba9bb53c5e6ba184ae0fcbde1852d29))

## [1.10.0](https://github.com/jolars/basin/compare/v1.9.0...v1.10.0) (2026-09-10)

### Features
- **lm:** add opt-in pivoted QR solves ([`bddb3f3`](https://github.com/jolars/basin/commit/bddb3f3a9a7c38dd589ef29c63deedf73d1eefda))
- **skills:** add perf investigation skill ([`d11d7e9`](https://github.com/jolars/basin/commit/d11d7e9122d06b403fd5b075cee8c2c73528554a))

### Bug Fixes
- **lbfgsb:** enforce line-search box constraints ([`47d4c52`](https://github.com/jolars/basin/commit/47d4c5203a9fd3dd625926f9dc79f33874344ae9)), fixes [#90](https://github.com/jolars/basin/issues/90)

### Performance Improvements
- **cobyla:** specialize small LPs against PRIMA ([`525e1f4`](https://github.com/jolars/basin/commit/525e1f46478a1a91872e196d8b821deb6760dfc8))
- **cobyla:** optimize kernels and parameter reuse ([`30ad464`](https://github.com/jolars/basin/commit/30ad464a5bf7626eaf9be6e31461ceb01d066a18))
- **cobyla:** reuse driver workspaces ([`01e09eb`](https://github.com/jolars/basin/commit/01e09ebc2b545c6d2648f4946dc6438d27b4d152))

## [1.9.0](https://github.com/jolars/basin/compare/v1.8.0...v1.9.0) (2026-09-08)

### Features
- add globalized bounded Nelder-Mead ([`14065ca`](https://github.com/jolars/basin/commit/14065cac79707056b40ab6c3ad992c83c37d72e0))

### Performance Improvements
- reuse L-BFGS line search evaluations ([`da4f681`](https://github.com/jolars/basin/commit/da4f6814af8068f68f03bc521dca17488d0752bf))

## [1.8.0](https://github.com/jolars/basin/compare/v1.7.0...v1.8.0) (2026-09-07)

### Features
- add Brent root finder ([`04a3087`](https://github.com/jolars/basin/commit/04a3087b5ce644a1fa443db1c1364b03d13b207e))
- add Hager-Zhang line search ([`ddcc6c8`](https://github.com/jolars/basin/commit/ddcc6c8f4429addd06c01235916ffd829106bc52))
- add global-best particle swarm optimizer ([`95dd75d`](https://github.com/jolars/basin/commit/95dd75da750da36edb0ea67aa48d7618806a2154))
- **checkpoint:** resume stochastic solvers ([`cc91fc9`](https://github.com/jolars/basin/commit/cc91fc9da15b8931a5eb1c72e9d32cf52ae7ee9e))
- **executor:** add exact checkpoints ([`bd27839`](https://github.com/jolars/basin/commit/bd2783910f0b083218f543a48299a94971749fad))
- **solvers:** add simulated annealing ([`231121c`](https://github.com/jolars/basin/commit/231121c4059c2e0b2c5e839381639cb3ac0dba0a))
- **executor:** add cancellation tokens ([`7ea852e`](https://github.com/jolars/basin/commit/7ea852e209fde971ccd4c1768d800d4be29ac28e))
- support versioned linear algebra backends ([`b26e5e8`](https://github.com/jolars/basin/commit/b26e5e82b512a0f03b0e89c07f6d222ab972121c))
- export TRF damping traits ([`d4b2ca7`](https://github.com/jolars/basin/commit/d4b2ca75e3c363f23af86b5bde443d3e6da9b710)), refs [#84](https://github.com/jolars/basin/issues/84)

## [1.7.0](https://github.com/jolars/basin/compare/v1.6.0...v1.7.0) (2026-08-27)

### Features
- add phase one to barrier method ([`776850d`](https://github.com/jolars/basin/commit/776850d23a38a6a4471e83856bf2987137e62941))

## [1.6.0](https://github.com/jolars/basin/compare/v1.5.1...v1.6.0) (2026-08-25)

### Features
- add More-Sorensen trust-region strategy ([`574fe22`](https://github.com/jolars/basin/commit/574fe22822c54d5746d3047628e5c59e069fbec3))

## [1.5.1](https://github.com/jolars/basin/compare/v1.5.0...v1.5.1) (2026-08-06)

### Bug Fixes
- **tools:** regenerate lock, route torchvision to ROCm ([`6ef6378`](https://github.com/jolars/basin/commit/6ef63787fe25081f76ba755d176665c0ae5e9525))

## [1.5.0](https://github.com/jolars/basin/compare/v1.4.0...v1.5.0) (2026-07-20)

### Features
- add SphereBoxed to the problems corpus ([`2b966a5`](https://github.com/jolars/basin/commit/2b966a58c0db01b7ee25061c87328a20989fc405))
- add MA-SW-Chains via SolisWets chain operator ([`41c59e7`](https://github.com/jolars/basin/commit/41c59e741aae463d3e83f55024c3bd6d9cbc1c3c))
- add Solis-Wets adaptive random search ([`28c02c7`](https://github.com/jolars/basin/commit/28c02c7f5b0d5c58b5bfc88d26fd5c7cbef3529d))
- **solver:** add matrix-free `HessianProduct` mode for `TrustRegion` ([`a02048e`](https://github.com/jolars/basin/commit/a02048efb6f9279716e6e7334b6e1c6678488005))
- **observer:** add serde-gated CheckpointWriter observer ([`ba2d212`](https://github.com/jolars/basin/commit/ba2d212d3f449c19e13addbfbf006e19445c541f))
- **observer:** add Report and History starter observers ([`aba5ae5`](https://github.com/jolars/basin/commit/aba5ae5c7f075299b3e527d0c3884670e71e4ade))
- **observer:** add ObserverMode::NewBest ([`6cc840d`](https://github.com/jolars/basin/commit/6cc840d79857e81c736fe7199a27b5e22316ef99))

### Bug Fixes
- enforce nam_pool <= pop_size in both builders ([`69afad8`](https://github.com/jolars/basin/commit/69afad83f81d20b69a7c085826e2cc6361615bcf))
- reject non-finite fresh-chain scales ([`984a572`](https://github.com/jolars/basin/commit/984a572ea8df898a859d0ba0dc1e18cc7ab5bafd))
- sort NaN costs last in population sorts ([`a9f7f66`](https://github.com/jolars/basin/commit/a9f7f6624f415e8661a8eecd157b5c068974dc0c))
- repair LS chain eligibility and retention ([`4852675`](https://github.com/jolars/basin/commit/4852675e27a63d22f4c85741f82064881f81f686))

## [1.4.0](https://github.com/jolars/basin/compare/v1.3.0...v1.4.0) (2026-06-29)

### Features
- **solvers:** add basin-hopping global solver ([`cbc62e2`](https://github.com/jolars/basin/commit/cbc62e29f78d1414116649ca0633a92b27279478))

## [1.3.0](https://github.com/jolars/basin/compare/v1.2.0...v1.3.0) (2026-06-24)

### Features
- add the least-squares family to ndarray (+ Trf on `Vec<f64>`) ([`67b38d8`](https://github.com/jolars/basin/commit/67b38d81b5d55ee4dfbaa198acb910e561c3b181))
- add Bfgs support for the ndarray backend ([`f2c50ba`](https://github.com/jolars/basin/commit/f2c50ba5b7bc5e2538f520c043b8951a678326c0))

### Bug Fixes
- **security:** bump esbuild ([`60c2b73`](https://github.com/jolars/basin/commit/60c2b73fe6dd1ea40bf7141e0e75368a34e2857d))

## [1.2.0](https://github.com/jolars/basin/compare/v1.1.0...v1.2.0) (2026-06-22)

### Features
- **executor:** add from_start convenience constructor ([`ea1164b`](https://github.com/jolars/basin/commit/ea1164bf52f458f230d268d39be28d31ea7134d0))
- **solver:** add trust-region Newton solver ([`7cbd2d4`](https://github.com/jolars/basin/commit/7cbd2d46f70164f4ce16794223c905a40d53794b))
- **backends:** add nalgebra-lapack feature for LAPACK-backed factorizations ([`1742321`](https://github.com/jolars/basin/commit/1742321469ab8e75beadb3951ac4b9131892e7dd))
- **bench:** add basin-vs-nlopt NEWUOA convergence comparison ([`1e2eb46`](https://github.com/jolars/basin/commit/1e2eb465ca776d28f30912fe6fe6fdcd9711f060))

## [1.1.0](https://github.com/jolars/basin/compare/v1.0.0...v1.1.0) (2026-06-21)

### Features
- **solvers:** add MADS (OrthoMADS) derivative-free solver ([`fc5b065`](https://github.com/jolars/basin/commit/fc5b065ce37fd6e84b32b190d4258fd45bdf4344))
- **solvers:** add COBYLA (nonlinear-constrained DFO) ([`115f368`](https://github.com/jolars/basin/commit/115f368800ae3c55976a628c207a93e5384076d4))
- **solvers:** add LINCOA (linearly-constrained model-based DFO solver) ([`e181ab3`](https://github.com/jolars/basin/commit/e181ab32750ee263781f8b09e5e56ea53efc638c))
- **solvers:** add BOBYQA bound-constrained model-based DFO (#46) ([`1274ac3`](https://github.com/jolars/basin/commit/1274ac3e177d9f3a59f204e2e6355732439d5c6e))
- **solvers:** add Powell's NEWUOA derivative-free solver (#44) ([`d81a28e`](https://github.com/jolars/basin/commit/d81a28e392a6bf2fd904238e5142f27cfbe88598))

## [1.0.0](https://github.com/jolars/basin/compare/v0.12.0...v1.0.0) (2026-06-10)

### Breaking changes
- remove deprecated solver aliases and builder shims ([`d3ebd30`](https://github.com/jolars/basin/commit/d3ebd309edc1c680b4ed1fb593645224fa593193))

### Features
- **backends:** enable `Vec<F>` backend on LM and GaussNewton ([`6735709`](https://github.com/jolars/basin/commit/6735709adcc9c1c1d48a217ffedd922c4e441c70))
- remove deprecated solver aliases and builder shims ([`d3ebd30`](https://github.com/jolars/basin/commit/d3ebd309edc1c680b4ed1fb593645224fa593193))
- **solvers:** add `BrentDerivative` 1D solver ([`161cb67`](https://github.com/jolars/basin/commit/161cb6709cb4e981c60d7ff744c90273762dc619))

### Bug Fixes
- **math:** clear panic on non-finite bounds in sample_uniform_box ([`53e189b`](https://github.com/jolars/basin/commit/53e189bb83ccdb9b96ea46d11d1890d384d4f8a7)), closes [#41](https://github.com/jolars/basin/issues/41)

### Performance Improvements
- fuse cost and gradient computations in More-Thuente line search ([`3dc0201`](https://github.com/jolars/basin/commit/3dc02018ebc70b6392896c22e5ebd75b26824cf0))

## [0.12.0](https://github.com/jolars/basin/compare/v0.11.0...v0.12.0) (2026-06-09)

### Breaking changes
- add `NllsState` and `ScalarState` ([`7dfdaff`](https://github.com/jolars/basin/commit/7dfdaffc55fbef5e50271f4f6006d3de5743f427))
- **math:** curate the public math-tier surface for 1.0 (C2) ([`9411824`](https://github.com/jolars/basin/commit/9411824d603e4c14293cdc4cfb4ddb4c0fd62bca))

### Features
- **solver:** add `GoldenSection` 1D solver ([`f4bc284`](https://github.com/jolars/basin/commit/f4bc28491cf977bbb9d2496ccaf4a33431fa6bfe))
- add `NllsState` and `ScalarState` ([`7dfdaff`](https://github.com/jolars/basin/commit/7dfdaffc55fbef5e50271f4f6006d3de5743f427))
- add `TerminationCriterion::reset` hook for safe inner-criteria reuse ([`3e56bae`](https://github.com/jolars/basin/commit/3e56baea01695e2891c296556440efd4f4793dea))

## [0.11.0](https://github.com/jolars/basin/compare/v0.10.0...v0.11.0) (2026-06-07)

### Breaking changes
- move CMA-ES distribution into CmaEsState (B8) ([`9c48802`](https://github.com/jolars/basin/commit/9c48802778ae3901dfdaa8bd4f4a45ee36c53714))
- mark growable public enums #[non_exhaustive] ([`8254680`](https://github.com/jolars/basin/commit/82546800198e4b70d455362e26848808069060f9))

### Features
- add per-backend QuasiNewtonState aliases (B4) ([`295fe75`](https://github.com/jolars/basin/commit/295fe7516daafe80fa6b9cbe79150445946de5e4))
- add `new()` to NelderMead and deprecate `standard()` ([`7d3a7b2`](https://github.com/jolars/basin/commit/7d3a7b26fbaf9b47afd980fe0b8e7c40582ebc28))
- move CMA-ES distribution into CmaEsState (B8) ([`9c48802`](https://github.com/jolars/basin/commit/9c48802778ae3901dfdaa8bd4f4a45ee36c53714))
- mark growable public enums #[non_exhaustive] ([`8254680`](https://github.com/jolars/basin/commit/82546800198e4b70d455362e26848808069060f9))

### Performance Improvements
- parallelize population-based solvers ([`74f281d`](https://github.com/jolars/basin/commit/74f281d953a465911768af0e8251d40ba25877b9))
- parallelize numerical gradients, jacobians, hessians ([`9fa265a`](https://github.com/jolars/basin/commit/9fa265ae8298da11fce1f6339f7f61da0215a6a0))

## [0.10.0](https://github.com/jolars/basin/compare/v0.9.0...v0.10.0) (2026-06-02)

### Breaking changes
- add `best_cost`, `best_iter` and friends to `BasicState` ([`c5e425a`](https://github.com/jolars/basin/commit/c5e425a0e835dbf47ff7fc964f97ff966fa6fcec)), closes [#36](https://github.com/jolars/basin/issues/36)

### Features
- **solvers:** add `DeInject` solver ([`ca34b5c`](https://github.com/jolars/basin/commit/ca34b5c88e79d3b6420a9e00af277704e6b0ef85))
- add `best_cost`, `best_iter` and friends to `BasicState` ([`c5e425a`](https://github.com/jolars/basin/commit/c5e425a0e835dbf47ff7fc964f97ff966fa6fcec)), closes [#36](https://github.com/jolars/basin/issues/36)
- add `scratch` buffer for simplex state ([`5255d75`](https://github.com/jolars/basin/commit/5255d750ad932bfce35d51f4fc6f57be21f19eac))
- add `core::observer::Observe<S>` trait ([`6b740ac`](https://github.com/jolars/basin/commit/6b740ac2e03a041876e392ad35ce5a04d0e371b2))
- **solvers:** add vanilla mini-batch SGD solver ([`916fa7f`](https://github.com/jolars/basin/commit/916fa7f28aeb112df402418bb1f05be7104b23f4))

### Performance Improvements
- **solvers:** reduce allocations in Nelder-Mead ([`514c4a0`](https://github.com/jolars/basin/commit/514c4a07275211af8325841061f29f66797f57bc))
- speed up `SGD::next_iter()` ([`b9fa041`](https://github.com/jolars/basin/commit/b9fa041b206dda373a4ef5cf980a415816ca4538))

## [0.9.0](https://github.com/jolars/basin/compare/v0.8.0...v0.9.0) (2026-05-31)

### Features
- lower rust version requirement to 1.87.0 ([`7ca5342`](https://github.com/jolars/basin/commit/7ca53421f6a398a7d523e74dd552d41892df65b6))
## [0.8.0](https://github.com/jolars/basin/compare/v0.7.0...v0.8.0) (2026-05-29)

### Breaking changes
- **problem:** migrate to `Problem<P>` design, absorb counting ([`867f371`](https://github.com/jolars/basin/commit/867f371fa0ffe6a3df679d69323a8296f43c324a)), closes [#32](https://github.com/jolars/basin/issues/32)
- **problem:** typed hard-abort error on problem traits ([`6b46d57`](https://github.com/jolars/basin/commit/6b46d570e651bc3ce74a0d989e9c16a1bb4f5f1c))

### Features
- dual-license the package under apache v2 and MIT ([`9a33eeb`](https://github.com/jolars/basin/commit/9a33eebd6a01f8e12b19ce8ddd43cc9b5746ad8a))
- **solvers:** add differential evolution solver (`De`) ([`7a09e0a`](https://github.com/jolars/basin/commit/7a09e0a8bef8aaddb021e9615b7b953f9669e00e))
- **problem:** migrate to `Problem<P>` design, absorb counting ([`867f371`](https://github.com/jolars/basin/commit/867f371fa0ffe6a3df679d69323a8296f43c324a)), closes [#32](https://github.com/jolars/basin/issues/32)
- **problem:** typed hard-abort error on problem traits ([`6b46d57`](https://github.com/jolars/basin/commit/6b46d570e651bc3ce74a0d989e9c16a1bb4f5f1c))
- **problem:** fused cost+grad/residual+jac via subtrait hierarchy ([`c08d595`](https://github.com/jolars/basin/commit/c08d5952f64697fdfd38634d817d71d5e857e8e8))
- **termination:** add NoImprovement criterion ([`c06ff76`](https://github.com/jolars/basin/commit/c06ff7649d48e7a9dc09e809fddf45ab7f159cf6))
- **termination:** add `TargetCost` criteria ([`690a82b`](https://github.com/jolars/basin/commit/690a82b1ffead98cdd3d15636adb909c3ebdefec))
## [0.7.0](https://github.com/jolars/basin/compare/v0.6.0...v0.7.0) (2026-05-28)

### Features
- **backends:** add support for ndarray in CmaEs solvers ([`3ad8bfb`](https://github.com/jolars/basin/commit/3ad8bfb6c887a49ee0e60f39f850d1ffbfffc211))
## [0.6.0](https://github.com/jolars/basin/compare/v0.5.0...v0.6.0) (2026-05-27)

### Features
- **backends:** support CmaEs in Vec backend ([`02ad27c`](https://github.com/jolars/basin/commit/02ad27c70e2adb629553be89d25da111e696d240))
- **backends:** add ndarray support for LBFGS ([`58a298f`](https://github.com/jolars/basin/commit/58a298f5c7a7941e3f57207e1246c22b62a196ee))
- **backends:** add Vec support for the BFGS solver ([`cf5f5ba`](https://github.com/jolars/basin/commit/cf5f5ba909f22082e6beab038154096da260610f))
## [0.5.0](https://github.com/jolars/basin/compare/v0.4.0...v0.5.0) (2026-05-26)

### Breaking changes
- make barrier/augmented-Lagrangian methods inner-solver-agnostic ([`5a4f369`](https://github.com/jolars/basin/commit/5a4f369773ff3828fe14853deaf2982b9630ad2f))
- rename BoxConstrained → BoxConstraints ([`7d60b0f`](https://github.com/jolars/basin/commit/7d60b0ffdf42cc655a2df8b60ddd1f08467cdc2e))

### Features
- add `MatVec` + `MatTransposeVec` to vec, ndarray backends ([`320173f`](https://github.com/jolars/basin/commit/320173f5bf0ae0389163a3586dcdfde01f6e0509))
- make barrier/augmented-Lagrangian methods inner-solver-agnostic ([`5a4f369`](https://github.com/jolars/basin/commit/5a4f369773ff3828fe14853deaf2982b9630ad2f))
- add linear equality constraints (Ax = b) and augmented Lagrangian method ([`aa038bc`](https://github.com/jolars/basin/commit/aa038bcff613d173dae584e437fa38151ee2cbf9))
- add linear inequality constraints (Ax ≤ b) and log-barrier method ([`c7f2e24`](https://github.com/jolars/basin/commit/c7f2e24f493a7d8ae3c92016e747761ce8c67f67))
- **web:** live contour beside the playground code (phase 2) ([`8a21eda`](https://github.com/jolars/basin/commit/8a21edabadc86ed89c114e79f54cbe855dbd263c))
- **web:** add interactive code-gen playground to landing page ([`29f10b2`](https://github.com/jolars/basin/commit/29f10b2e65bae65e3ce60983fb05c5206d99419b))
## [0.4.0](https://github.com/jolars/basin/compare/v0.3.0...v0.4.0) (2026-05-21)

### Features
- add per-coordinate initial step-size to CMA-ES (with_stds) ([`fb97d0a`](https://github.com/jolars/basin/commit/fb97d0afd8d6c389cd747ab7ea0942cc4838dc77))
- add numerical gradients/hessians/jacobians ([`bef3fdc`](https://github.com/jolars/basin/commit/bef3fdcd2dd5b5350faafbe510fa75de8a895993))
- add Polyak momentum to GD solver ([`9b9ab93`](https://github.com/jolars/basin/commit/9b9ab9351e6814e9310cd4970918855d7ce5a8f9))
- **web:** restructure into landing + docs + visualizer site ([`727de34`](https://github.com/jolars/basin/commit/727de34e4afc51431003b171b850ae74dfc0efcb))
## [0.3.0](https://github.com/jolars/basin/compare/v0.2.0...v0.3.0) (2026-05-20)

### Breaking changes
- **nlls:** damp Levenberg-Marquardt with Marquardt diagonal scaling ([`fdde644`](https://github.com/jolars/basin/commit/fdde64488cc788052f2016959657a86e5e142ba4)), closes [#6](https://github.com/jolars/basin/issues/6)

### Features
- add competitor-bench crate for comparisons ([`bbacbf6`](https://github.com/jolars/basin/commit/bbacbf6d12aa486a3eac521b34a6f47f5cd5a66b))
- **nlls:** add MINPACK ftol/xtol convergence tests to Levenberg-Marquardt ([`2bad473`](https://github.com/jolars/basin/commit/2bad473685f87d0a6b472e546689a1ea567819ca)), closes [#8](https://github.com/jolars/basin/issues/8)
- **termination:** add RelativeGradientTolerance framework criterion ([`70b5cb6`](https://github.com/jolars/basin/commit/70b5cb6f6c9e12f6c07ace6c256e583167cbd7ab))
- **nlls:** add MINPACK gtol (relative gradient) test to Levenberg-Marquardt ([`5a60145`](https://github.com/jolars/basin/commit/5a601451ea4c41b4a1eee2424cb5d58766962fbc))

### Bug Fixes
- **nlls:** damp Levenberg-Marquardt with Marquardt diagonal scaling ([`fdde644`](https://github.com/jolars/basin/commit/fdde64488cc788052f2016959657a86e5e142ba4)), closes [#6](https://github.com/jolars/basin/issues/6)

### Performance Improvements
- **nlls:** reuse JᵀJ and Jᵀr across rejected Levenberg-Marquardt steps ([`deb9bae`](https://github.com/jolars/basin/commit/deb9bae565397b928062db836e517f852446639c))
## [0.2.0](https://github.com/jolars/basin/compare/v0.1.0...v0.2.0) (2026-05-19)

### Breaking changes
- bump MSRV to 1.91.1 and unwind CRAN-related dep pins ([`2a64a51`](https://github.com/jolars/basin/commit/2a64a518d55db9b106fa2b2d08729462725da175))

### Features
- add `ndarray-blas` feature ([`b424d9c`](https://github.com/jolars/basin/commit/b424d9c9cba0dd11b900c252464a20bba7bde395))
- add `parallel` feature ([`7919632`](https://github.com/jolars/basin/commit/79196320d669d80a16581a03fdbea1917e6821a5))
- implement L-BFGS (unbounded) ([`4df3dbb`](https://github.com/jolars/basin/commit/4df3dbb1296ffdc55d786addc08842226d3cd905))

### Performance Improvements
- **nlls:** cache r and J across iterations in GN, LM, TRF ([`aef1197`](https://github.com/jolars/basin/commit/aef11970d2fe24beabd5b63f93fd3f4633829049))
## [0.1.0](https://github.com/jolars/basin/releases/tag/v0.1.0) (2026-05-19)

### Breaking changes
- rename step_size to line_search ([`15b0d42`](https://github.com/jolars/basin/commit/15b0d4240e00c2c53920ad3fafdac3142bb9f3e3))
- simpplify API ([`b19d6b7`](https://github.com/jolars/basin/commit/b19d6b7688e41fd79fe61e59c6f14d2793f592b1))
- update return value to `OptimizationResult` ([`7943351`](https://github.com/jolars/basin/commit/794335183ceb812b09014cbd3f0adf4c0582001a))

### Features
- add `<Mode>` trait for NelderMead solver ([`2f4421a`](https://github.com/jolars/basin/commit/2f4421a361d429e56df0fcc7f7d8c97c16f8c0d4))
- add bounded cma-es injected solver ([`38b3a9b`](https://github.com/jolars/basin/commit/38b3a9b58d6ccd315cde791ea2695cce57627fb8))
- add L-BFGS-B solver ([`570db88`](https://github.com/jolars/basin/commit/570db8893a7bc5c175e2f8fe16efe0a07121112e))
- add Moré-Thuente line search ([`991a2e9`](https://github.com/jolars/basin/commit/991a2e9fa5e80eae6225b91cdc2bc25f4af83d66))
- add MA-LSCh-CMA solver ([`7c37901`](https://github.com/jolars/basin/commit/7c379010ea821f65230ab969734de56c0e537f9e))
- add SSGA solver ([`1c4fc46`](https://github.com/jolars/basin/commit/1c4fc4675a48b24c9c2b01aa71195b0ac3bc8472))
- add Rastrigin test problem ([`6cbc73e`](https://github.com/jolars/basin/commit/6cbc73e93f4f0f18f25d6d9a83192c77f93a7e0e))
- add CmaInject solver ([`f46b685`](https://github.com/jolars/basin/commit/f46b6853b337cbadc847640923fdf961492ccc2f))
- add inner executor ([`3638d02`](https://github.com/jolars/basin/commit/3638d02c546dda32c322786c8636af2c89e94af5))
- add bounded CMA-ES solver ([`2508b6d`](https://github.com/jolars/basin/commit/2508b6d8fba04df305272bde69009255c32d2e4a))
- add CMA-ES solver ([`d5161c2`](https://github.com/jolars/basin/commit/d5161c215185ba218e1526f0478de9b56080df47))
- add random search solver ([`a84b3d0`](https://github.com/jolars/basin/commit/a84b3d0178906f4bab40038b5473e085f2986baa))
- add a trf solver ([`ba2a5b7`](https://github.com/jolars/basin/commit/ba2a5b74ce223f4bfb44d29b055037f83f517dfe))
- implement projected gradient ([`6137503`](https://github.com/jolars/basin/commit/6137503675eced844b71275391f5a7e7577bf30d))
- implement Levenberg-Marquardt solver ([`edac7a2`](https://github.com/jolars/basin/commit/edac7a2ae48601de71c939a90718d400140b45e0))
- add sparse linear algebra backends ([`4544ebd`](https://github.com/jolars/basin/commit/4544ebd2882227aa3ead4be2fce59db614298a88))
- add Gauss Newton solver ([`7da924b`](https://github.com/jolars/basin/commit/7da924b8cf5651c3645e9a332b5aeeb1c351500f))
- design linalg trait math backend ([`51a2130`](https://github.com/jolars/basin/commit/51a21303f76227fac0c061c09a5e6ea02b3176b1))
- add Residual and Jacobian traits ([`04e4d79`](https://github.com/jolars/basin/commit/04e4d79a707b45cea23d544120b004d79136b75a))
- **web:** make curves smoother ([`ccd6bb8`](https://github.com/jolars/basin/commit/ccd6bb864944a9174f5b76f0c7ab7b969baa0695))
- add Goldstein-Price problem ([`b64fd80`](https://github.com/jolars/basin/commit/b64fd800a74e8ce26c744cdac0a01d051a622676))
- add Matyas and McCormick problems ([`8ee942b`](https://github.com/jolars/basin/commit/8ee942b895620220584b8202cdca4478223369c9))
- **web:** add theme toggle ([`ab4f0d7`](https://github.com/jolars/basin/commit/ab4f0d75c766306c7ff7f870af31b4b0cf980e7b))
- add wasm crate and web app ([`9f3b2bb`](https://github.com/jolars/basin/commit/9f3b2bb49710936cbc082dbee7622b7d2b69f663))
- add Booth and Beale problems ([`f395e61`](https://github.com/jolars/basin/commit/f395e61ec62c79cb90ce7112e810e83166fa4e80))
- add Sphere test problem ([`8a41cc0`](https://github.com/jolars/basin/commit/8a41cc0cff7094c41d86fe5bef421d527a8b04ea))
- add scaffolding and metadata for example problems ([`790807d`](https://github.com/jolars/basin/commit/790807d64c9948a5c018191a513acdce0e9b0669))
- consolidate problems into a separate module ([`639567b`](https://github.com/jolars/basin/commit/639567b402a7ba0e3bac1afebaf08f2d9089090e))
- allow `next_iter` to report mid-termination ([`b1b2b36`](https://github.com/jolars/basin/commit/b1b2b3664e7acdeddd12063dad536e6abc71c9b7))
- implement bfgs solver ([`6c546f3`](https://github.com/jolars/basin/commit/6c546f3b78296dcd29337b8926d2d4a62888f5fb))
- rename step_size to line_search ([`15b0d42`](https://github.com/jolars/basin/commit/15b0d4240e00c2c53920ad3fafdac3142bb9f3e3))
- add Brent method ([`e1c9605`](https://github.com/jolars/basin/commit/e1c9605d79ee7a48b064fff54585dd1e678ebd1f))
- add `run_loop` to compose inner solvers ([`67438a0`](https://github.com/jolars/basin/commit/67438a0aee40fa4ccdf9569146b97959df1dac12))
- add faer backend ([`c5ca8dd`](https://github.com/jolars/basin/commit/c5ca8dd10e0da2a9719d6dbb96d1fa14728f8973))
- add ndarray backend ([`a3932ed`](https://github.com/jolars/basin/commit/a3932edbd90eb10c949f59f154218e5598ef2438))
- add gradient evals counts ([`845c986`](https://github.com/jolars/basin/commit/845c98657fa543831e55c14cd9375552bed43fff))
- implement cost eval tracking ([`bc9de31`](https://github.com/jolars/basin/commit/bc9de31099362555954a85d4dfe28a3ff68e0de1))
- add BasicSimplexState ([`5864c1c`](https://github.com/jolars/basin/commit/5864c1c48114635b82c5ad40a924a879b01018d9))
- simpplify API ([`b19d6b7`](https://github.com/jolars/basin/commit/b19d6b7688e41fd79fe61e59c6f14d2793f592b1))
- update return value to `OptimizationResult` ([`7943351`](https://github.com/jolars/basin/commit/794335183ceb812b09014cbd3f0adf4c0582001a))
- **solvers:** implement Nelder-Mead ([`6ddd8d6`](https://github.com/jolars/basin/commit/6ddd8d601f39932281eabf3cc5167195cbef5730))
- add termination criteria ([`ecafbdd`](https://github.com/jolars/basin/commit/ecafbdde0da260e982173241f5d0d0e1edbaafc7))
- add nalgebra backend ([`4b97e17`](https://github.com/jolars/basin/commit/4b97e1753d6043ced20443e01b795d8d8a4df91f))
- add `StepSize` trait and add to GD solver ([`d26ce45`](https://github.com/jolars/basin/commit/d26ce4531cdcabd28d52f0b0a3c6012133e06f0c))
- add gradient descent ([`d7b2fdc`](https://github.com/jolars/basin/commit/d7b2fdc8c4a1c037575e60d35c59f4d04c97de9b))

### Bug Fixes
- **web:** decrease height of plot window ([`e964039`](https://github.com/jolars/basin/commit/e964039cd8477d1b96dad988bfb357a4cc170a26))
