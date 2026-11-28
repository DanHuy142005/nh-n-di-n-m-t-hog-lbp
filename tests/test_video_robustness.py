from dataclasses import replace
from threading import Event
import unittest
from unittest.mock import Mock,patch

import cv2
import numpy as np

from detectors import DetectorConfig,detection_view
from helper import ROOT, ARCHIVE_ROOT,read_image
from main import parse_args
from maskdetection import FaceResult,MaskDetector
from realtime import FlowTracker,LiveMaskDetector,VideoDetector,WebcamDetector,scale_results
from utils import VideoPlayback


class VideoRobustnessTests(unittest.TestCase):
    def test_video_cli_controls_validate_budget(self):
        self.assertEqual(parse_args([]).video_detect_width,960)
        for option in (['--video-detect-width','-1'],['--redetect-interval','0'],
                       ['--redetect-interval','nan']):
            import contextlib,io
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                parse_args(option)

    def test_scaling_preserves_eyes_and_roll_geometry(self):
        result=FaceResult((300,120,600,420),((340,180,380,220),),'Mask','Unknown','LBP Rotated',None,30,
                          ((300,120),(600,120),(600,420),(300,420)))
        mapped=scale_results([result],(720,960,3),(240,320,3))[0]
        self.assertEqual(mapped.box,(100,40,200,140))
        self.assertEqual(mapped.eyes,((113,60,127,73),))
        self.assertEqual(mapped.quad,((100.,40.),(200.,40.),(200.,140.),(100.,140.)))
        self.assertEqual(mapped.angle,30)

    def test_video_first_scan_keeps_high_resolution_and_enables_small_faces(self):
        analyzer=MaskDetector('lbp',DetectorConfig(video_mode=True))
        frame=np.random.default_rng(61).integers(10,70,(540,960,3),dtype=np.uint8)
        face=FaceResult((100,90,135,125),(),'Unknown','Unknown','LBP')
        detector=LiveMaskDetector(analyzer,clock=lambda:0.)
        with patch.object(analyzer,'face_regions',return_value=[]), \
             patch.object(analyzer,'detect',return_value=[face]) as scan:
            found=detector.detect(frame)
        self.assertEqual(scan.call_args.args[0].shape[1],960)
        self.assertTrue(scan.call_args.kwargs['small_faces'])
        self.assertEqual(found[0].box,face.box)

    def test_slow_fine_video_scans_still_cover_all_lbp_roll_angles(self):
        analyzer=MaskDetector('lbp',DetectorConfig(video_mode=True))
        detector=LiveMaskDetector(analyzer)
        frame=np.random.default_rng(74).integers(10,70,(180,320,3),dtype=np.uint8)
        seen=[]
        with patch.object(analyzer,'detect',side_effect=lambda f,**kw:seen.extend(kw['pose_angles']) or []):
            for t in (0.,2.,4.,6.):detector._video_scan(frame,cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),[],(0,),t)
        self.assertEqual(set(seen),{0,15,-15,30,-30,45,-45})

    def test_primary_video_pass_keeps_support_scans_periodic(self):
        analyzer=MaskDetector('lbp',DetectorConfig(video_mode=True));detector=LiveMaskDetector(analyzer)
        frame=np.random.default_rng(76).integers(0,255,(180,320,3),dtype=np.uint8)
        face=FaceResult((100,40,150,100),(),'Unknown','Unknown','LBP')
        with patch.object(analyzer,'detect',return_value=[face]) as scan:
            for t in (0.,.7,2.1):
                detector.clock=lambda:t
                detector._video_scan(frame,cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),[],(0,),t)
        self.assertEqual(scan.call_count,3)
        self.assertNotIn('primary_only',scan.call_args_list[0].kwargs)
        self.assertTrue(scan.call_args_list[1].kwargs['primary_only'])
        self.assertNotIn('primary_only',scan.call_args_list[-1].kwargs)

    def test_primary_hog_pass_does_not_run_other_global_face_cascades(self):
        import dlib
        analyzer=MaskDetector('hog',DetectorConfig(video_mode=True))
        frame=np.random.default_rng(77).integers(0,255,(160,240,3),dtype=np.uint8)
        class Detector:
            def run(self,*args):return [dlib.rectangle(50,30,139,129)],[1.],[]
        with patch.object(analyzer,'face',Detector()), \
             patch.object(analyzer,'haar') as haar, \
             patch.object(analyzer,'face_regions',side_effect=AssertionError('Unexpected global recovery')):
            haar.detectMultiScale3.side_effect=AssertionError('HOG primary scan must stay independent')
            found=analyzer.detect(frame,small_faces=True,primary_only=True)
        self.assertEqual(len(found),1)

    def test_video_mode_keeps_native_mask_glasses_and_45_degree_roll(self):
        from detectors import rotated_view
        path=ARCHIVE_ROOT/'Dataset/withmask/with_mask_76_count_1.jpg'
        if not path.exists():self.skipTest('Local example unavailable')
        frame=read_image(path);frame=cv2.resize(frame,(320,round(frame.shape[0]*320/frame.shape[1])))
        frame,_=rotated_view(frame,45)
        now=[0.];analyzer=MaskDetector('lbp',DetectorConfig(video_mode=True))
        detector=LiveMaskDetector(analyzer,clock=lambda:now[0]);found=[]
        for t in (0.,.8,1.6):
            now[0]=t;found=detector.detect(frame)
        self.assertTrue(any(r.source.startswith('LBP Rotated') and r.mask=='Mask' for r in found))

    def test_hog_small_pass_enhances_detection_but_preserves_attribute_pixels(self):
        import dlib
        analyzer=MaskDetector('hog',DetectorConfig(video_mode=True))
        frame=np.random.default_rng(62).integers(10,70,(160,200,3),dtype=np.uint8)
        enhanced,gray=detection_view(frame,'hog')
        class Capture:
            def run(self,image,upsample,threshold):
                np.testing.assert_array_equal(image,cv2.cvtColor(enhanced,cv2.COLOR_BGR2RGB))
                self.upsample=upsample
                return [dlib.rectangle(30,20,119,129)],[1.0],[0]
        native=Capture()
        with patch.object(analyzer,'face',native),patch.object(analyzer,'haar') as haar, \
             patch.object(analyzer,'face_regions',return_value=[]), \
             patch.object(analyzer,'_eyes',return_value=()), \
             patch('maskdetection.oronasal_eye_region_comparison',return_value=('Unknown',None)) as attributes:
            haar.detectMultiScale3.return_value=([],[],[])
            results=analyzer.detect(frame,small_faces=True)
        self.assertEqual(native.upsample,1)
        self.assertEqual(len(results),1)
        np.testing.assert_array_equal(attributes.call_args.args[0],frame[20:130,30:120])

    def test_tiny_lbp_does_not_need_two_eye_windows_if_cascades_agree(self):
        analyzer=MaskDetector('lbp',DetectorConfig(video_mode=True))
        frame=np.random.default_rng(63).integers(10,80,(180,240,3),dtype=np.uint8)
        with patch.object(analyzer.face,'detectMultiScale',return_value=[(50,50,28,28)]), \
             patch.object(analyzer.face,'pose_candidates',return_value=[]), \
             patch.object(analyzer,'haar') as haar,patch.object(analyzer,'_eyes',return_value=((55,55,65,65),)), \
             patch.object(analyzer,'_video_face_support',return_value=True), \
             patch.object(analyzer,'face_regions',return_value=[]):
            haar.detectMultiScale3.return_value=([(50,50,28,28)],[],[3.5])
            found=analyzer.detect(frame,small_faces=True)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0].source,'LBP')

    def test_fast_template_recovery_finds_motion_outside_old_search_radius(self):
        frame=np.zeros((240,400,3),np.uint8)
        frame[60:200,80:180]=np.random.default_rng(64).integers(0,256,(140,100,3),dtype=np.uint8)
        face=FaceResult((80,60,180,200),(),'Unknown','Unknown','HOG')
        tracker=FlowTracker(preserve_rotation=True)
        tracker.reset(frame,[face],0.)
        moved=cv2.warpAffine(frame,np.float32([[1,0,42],[0,1,8]]),(400,240))
        with patch.object(tracker,'_flow',return_value=(None,None)):
            found=tracker.update(moved,1/30)
        self.assertEqual(len(found),1)
        np.testing.assert_allclose(found[0].box,(122,68,222,208),atol=2)

    def test_dark_low_contrast_face_seed_and_small_face_are_trackable(self):
        frame=np.full((150,200,3),8,np.uint8)
        patch_image=np.random.default_rng(65).integers(5,35,(45,36,3),dtype=np.uint8)
        frame[50:95,60:96]=patch_image
        face=FaceResult((60,50,96,95),(),'Unknown','Unknown','HOG')
        tracker=FlowTracker(preserve_rotation=True);tracker.reset(frame,[face],0.)
        self.assertEqual(len(tracker.update(frame,1/30)),1)
        tiny=np.random.default_rng(66).integers(0,255,(120,180,3),dtype=np.uint8)
        tracker.reset(tiny,[replace(face,box=(60,50,75,68))],0.)
        self.assertEqual(len(tracker.update(tiny,1/30)),1)

    def test_slow_measurement_is_accepted_only_when_current_image_still_matches(self):
        frame=np.zeros((240,320,3),np.uint8)
        frame[60:200,80:180]=np.random.default_rng(73).integers(0,255,(140,100,3),dtype=np.uint8)
        face=FaceResult((80,60,180,200),(),'Unknown','Unknown','HOG')
        tracker=FlowTracker();tracker.update(frame,2.)
        self.assertEqual(len(tracker.correct(frame,[face],0.,frame,2.)),1)
        blank=np.zeros_like(frame);tracker=FlowTracker();tracker.update(blank,2.)
        self.assertEqual(tracker.correct(frame,[face],0.,blank,2.),[])

    def test_multiple_faces_share_flow_pyramids(self):
        frame=np.random.default_rng(67).integers(0,255,(240,400,3),dtype=np.uint8)
        faces=[FaceResult((x,50,x+75,170),(),'Unknown','Unknown','HOG') for x in (30,150,270)]
        tracker=FlowTracker();tracker.reset(frame,faces,0.)
        with patch('cv2.calcOpticalFlowPyrLK',wraps=cv2.calcOpticalFlowPyrLK) as flow:
            found=tracker.update(frame,1/30)
        self.assertEqual(len(found),3)
        self.assertEqual(flow.call_count,2)

    def test_offline_analysis_uses_detail_frame_then_maps_back(self):
        frame=np.random.default_rng(68).integers(0,255,(240,320,3),dtype=np.uint8)
        detail=cv2.resize(frame,(960,720))
        analyzer=Mock();analyzer.detect.return_value=[FaceResult((300,180,600,600),(),'Unknown','Unknown','HOG')]
        detector=VideoDetector(lambda:analyzer,'hog',faces_only=True)
        found=detector.process(frame,0.,detail)
        self.assertEqual(analyzer.detect.call_args.args[0].shape,(720,960,3))
        self.assertEqual(found[0].box,(100,60,200,200))

    def test_async_analysis_keeps_analysis_and_display_coordinates_separate(self):
        frame=np.random.default_rng(69).integers(0,255,(240,320,3),dtype=np.uint8)
        detail=cv2.resize(frame,(960,720));seen=Event()
        analyzer=Mock()
        def detect(image):
            self.assertEqual(image.shape,(720,960,3));seen.set()
            return [FaceResult((300,180,600,600),(),'Unknown','Unknown','HOG')]
        analyzer.detect.side_effect=detect
        now=[0.]
        worker=WebcamDetector(analyzer_factory=lambda:analyzer,method='hog',faces_only=True,clock=lambda:now[0])
        try:
            worker.process(frame,detail)
            self.assertTrue(seen.wait(1))
            with worker.condition:
                self.assertTrue(worker.condition.wait_for(lambda:worker.completed is not None,timeout=1))
            now[0]=.03
            found=worker.process(frame,detail)
            self.assertEqual(found[0].box,(100,60,200,200))
        finally:worker.close()

    def test_detail_resize_is_deferred_to_sampled_offline_jobs(self):
        frame=np.random.default_rng(72).integers(0,255,(240,320,3),dtype=np.uint8)
        analyzer=Mock();analyzer.detect.return_value=[]
        detector=VideoDetector(lambda:analyzer,'hog',faces_only=True)
        resize=Mock(return_value=cv2.resize(frame,(960,720)))
        for i in range(12):detector.process(frame,i/30,resize)
        self.assertEqual(resize.call_count,3)

    def test_delayed_detection_follows_intermediate_video_motion(self):
        started,release,release_second=Event(),Event(),Event()
        initial=np.zeros((200,380,3),np.uint8)
        initial[60:160,70:150]=np.random.default_rng(75).integers(1,255,(100,80,3),dtype=np.uint8)
        calls=[0]
        class Analyzer:
            def detect(self,image):
                calls[0]+=1
                ys,xs=np.where(np.any(image>0,axis=2))
                result=FaceResult((int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)),(),
                                  'Unknown','Unknown','HOG')
                if calls[0]==1:
                    started.set()
                    if not release.wait(2):raise RuntimeError('Test scan not released')
                else:
                    if not release_second.wait(2):raise RuntimeError('Second test scan not released')
                return [result]
        now=[0.]
        worker=WebcamDetector(Analyzer(),faces_only=True,method='hog',clock=lambda:now[0])
        try:
            worker.process(initial);self.assertTrue(started.wait(1))
            for i in range(1,9):
                now[0]=i*.05
                moved=cv2.warpAffine(initial,np.float32([[1,0,i*10],[0,1,0]]),(380,200))
                worker.process(moved)
            release.set()
            with worker.condition:
                self.assertTrue(worker.condition.wait_for(lambda:worker.completed is not None,timeout=1))
            now[0]=.45;found=worker.process(moved)
            self.assertEqual(len(found),1)
            np.testing.assert_allclose(found[0].box,(150,60,230,160),atol=2)
        finally:
            release.set();release_second.set();worker.close()

    def test_preview_wait_does_not_add_delay_when_late_and_honors_quit(self):
        now=[0.]
        player=VideoPlayback(25,clock=lambda:now[0]);player.started=0.;player.next_index=1
        api=Mock();api.pollKey.side_effect=[-1,ord('q')]
        def advance(seconds):now[0]+=seconds
        self.assertEqual(player.wait_key(api,sleep=advance),ord('q'))
        self.assertLess(now[0],1/25)
        now[0]=1.;api.pollKey.side_effect=None;api.pollKey.return_value=-1
        sleeper=Mock();player.wait_key(api,sleep=sleeper);sleeper.assert_not_called()

    def test_real_user_video_small_faces_and_masked_faces_acquire(self):
        folder=ARCHIVE_ROOT/'artifacts/robustness_frames'
        small=folder/'5428307-uhd_3840_2160_25fps_50.jpg'
        masked=folder/'8689827-uhd_3840_2160_25fps_50.jpg'
        if not small.exists() or not masked.exists():self.skipTest('User-video fixture unavailable')
        for method in ('lbp','hog'):
            analyzer=MaskDetector(method,DetectorConfig(video_mode=True))
            found=LiveMaskDetector(analyzer,clock=lambda:0.).detect(read_image(small))
            self.assertGreaterEqual(len(found),5)
            found=LiveMaskDetector(analyzer,clock=lambda:0.).detect(read_image(masked))
            self.assertTrue(any(r.mask=='Mask' for r in found))

    def test_video_enhancement_does_not_accept_flat_walls_or_empty_user_room(self):
        wall=np.full((180,320,3),35,np.uint8)
        gradient=np.tile(np.linspace(8,90,320,dtype=np.uint8),(180,1))
        gradient=cv2.cvtColor(gradient,cv2.COLOR_GRAY2BGR)
        room=ARCHIVE_ROOT/'artifacts/robustness_frames/8656775-uhd_4096_2160_25fps_10.jpg'
        fixtures=[wall,gradient]
        if room.exists():fixtures.append(read_image(room))
        video=ROOT/'video test/8656775-uhd_4096_2160_25fps.mp4'
        if video.exists():
            from helper import VideoPaths
            paths=VideoPaths();capture=cv2.VideoCapture(paths.source(str(video)))
            try:
                capture.set(cv2.CAP_PROP_POS_FRAMES,24)
                ok,image=capture.read()
                if ok:fixtures.append(cv2.resize(image,(960,506),interpolation=cv2.INTER_AREA))
            finally:
                capture.release();paths.close()
        for method in ('lbp','hog'):
            analyzer=MaskDetector(method,DetectorConfig(video_mode=True))
            for frame in fixtures:
                self.assertEqual(LiveMaskDetector(analyzer,clock=lambda:0.).detect(frame),[])


if __name__=='__main__':unittest.main()
