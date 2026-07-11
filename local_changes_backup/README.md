# Local changes backup

各サブディレクトリは、対応する src/ 配下の外部リポジトリ(独自の.gitを持つ)で
コミットされていなかった変更(uncommitted_changes.diff)と新規ファイル(new_files/)のバックアップ。

一部のディレクトリには unpushed_commits.bundle も含まれる。これは元のリポジトリの
origin には反映されていない、ローカルのみのコミット履歴(git bundle create <path> origin/<branch>..HEAD)。
push権限が無い/他人のリポジトリのため、元のリモートには反映せずここに退避してある。

### bundleの復元方法
```
git clone <元のremote URL> restored_repo
cd restored_repo
git checkout <branch>
git fetch /path/to/unpushed_commits.bundle HEAD:recovered
git cherry-pick <branch>..recovered   # または git merge recovered
```

## orne_navigation
- source path: challenge_ws/src/orne_navigation
- remote: https://github.com/open-rdc/orne_navigation
- branch: refactor/noetic-devel
- commit at backup time: eb6d0f824e4c2e202976026d97bdc547f7132b36
- unpushed_commits.bundle: 6 commits ahead of origin/refactor/noetic-devel (push権限なし)

## sim_nav_ws_turtlebot3
- source path: sim_nav_ws/src/turtlebot3
- remote: https://github.com/open-rdc/turtlebot3
- branch: 3_cameras
- commit at backup time: 4b68ea2cec11a4099133368b0f8c5c8e0f479df5
- unpushed_commits.bundle: 1 commit ahead of origin/3_cameras (push権限なし)。sim_tel_ws_turtlebot3と同一コミット

## sim_tel_ws_turtlebot3
- source path: sim_tel_ws/src/turtlebot3
- remote: https://github.com/open-rdc/turtlebot3
- branch: 3_cameras
- commit at backup time: 4b68ea2cec11a4099133368b0f8c5c8e0f479df5
- unpushed_commits.bundle: 1 commit ahead of origin/3_cameras (push権限なし)。sim_nav_ws_turtlebot3と同一コミット

## waypoint_manager
- source path: sim_nav_ws/src/waypoint_manager
- remote: https://github.com/masakifujiwara1/waypoint_manager.git (他人の個人リポジトリ)
- branch: dev
- commit at backup time: 38432d54af69588523199bcd186733dfbf7319e2
- unpushed_commits.bundle: 1 commit ahead of origin/dev (他人のリポジトリのためpushしていない)

## real_tsudanuma2-3_sim
- source path: sim_tel_ws/src/real_tsudanuma2-3_sim
- remote: https://github.com/masakifujiwara1/real_tsudanuma2-3_sim.git
- branch: v2_light
- commit at backup time: 4a4657ea3fca14635fb3a895a5960706e1572ab6

## icart
- source path: challenge_ws/src/icart
- remote: https://github.com/open-rdc/icart.git
- branch: without-imu
- commit at backup time: dbd94afbecc3a59c504f963547c4874bac54d42b

## ypspur_ros
- source path: challenge_ws/src/ypspur_ros
- remote: https://github.com/openspur/ypspur_ros
- branch: master
- commit at backup time: f51576ab3513b921f9c8d26c86059e13679c5540

## urg_node
- source path: challenge_ws/src/urg_node
- remote: git@github.com:ros-drivers/urg_node.git
- branch: melodic-devel
- commit at backup time: 09ef6b9bab8e81555f85046e12cf8cae47029c03

