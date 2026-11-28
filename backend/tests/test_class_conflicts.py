from backend.sensors.small_object_refinement import reject_class_conflicts

def box(cls,score,xyxy):return dict(class_id=cls,confidence=score,bbox_xyxy=xyxy)

def test_stronger_plane_rejects_same_region_but_preserves_separate_drone():
    ds=[box(0,.6,[0,0,10,10]),box(1,.9,[0,0,10,10]),box(0,.7,[30,30,40,40])]
    result=reject_class_conflicts(ds)
    assert ds[0] not in result and ds[1] in result and ds[2] in result

def test_lower_confidence_or_nonoverlapping_alternative_cannot_veto_drone():
    ds=[box(0,.9,[0,0,10,10]),box(1,.7,[0,0,10,10]),box(2,.99,[30,30,40,40])]
    assert reject_class_conflicts(ds)==ds

def test_explicit_target_class_mapping_is_respected():
    ds=[box(2,.6,[0,0,10,10]),box(0,.9,[0,0,10,10])]
    assert reject_class_conflicts(ds,target_ids=(2,))==[ds[1]]
