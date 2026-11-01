using System;
using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEditor.XR.Management;
using UnityEditor.XR.Management.Metadata;
using UnityEngine;
using UnityEngine.XR.Management;
using UnityEngine.XR.OpenXR;

public static class BuildQuest {
    public static void Build() {
        const string root="Assets/XR";
        Directory.CreateDirectory(root);
        if(!EditorUserBuildSettings.SwitchActiveBuildTarget(BuildTargetGroup.Android,BuildTarget.Android)) throw new Exception("Android build support is missing");
        PlayerSettings.companyName="OpenArm";PlayerSettings.productName="OpenArm Native Teleop";
        PlayerSettings.SetApplicationIdentifier(BuildTargetGroup.Android,"org.openarm.questteleop");
        PlayerSettings.SetScriptingBackend(BuildTargetGroup.Android,ScriptingImplementation.IL2CPP);
        PlayerSettings.Android.targetArchitectures=AndroidArchitecture.ARM64;
        PlayerSettings.Android.minSdkVersion=AndroidSdkVersions.AndroidApiLevel29;
        PlayerSettings.Android.forceInternetPermission=true;
        PlayerSettings.runInBackground=true;
        var assets=AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/ProjectSettings.asset");
        if(assets.Length==0) throw new Exception("Player settings unavailable");
        var serialized=new SerializedObject(assets[0]);
        var input=serialized.FindProperty("activeInputHandler");if(input!=null){input.intValue=2;serialized.ApplyModifiedProperties();}
        var per=AssetDatabase.LoadAssetAtPath<XRGeneralSettingsPerBuildTarget>(root+"/GeneralSettings.asset");
        if(per==null){per=ScriptableObject.CreateInstance<XRGeneralSettingsPerBuildTarget>();AssetDatabase.CreateAsset(per,root+"/GeneralSettings.asset");}
        var general=AssetDatabase.LoadAssetAtPath<XRGeneralSettings>(root+"/AndroidSettings.asset");
        if(general==null){general=ScriptableObject.CreateInstance<XRGeneralSettings>();AssetDatabase.CreateAsset(general,root+"/AndroidSettings.asset");}
        var manager=AssetDatabase.LoadAssetAtPath<XRManagerSettings>(root+"/Manager.asset");
        if(manager==null){manager=ScriptableObject.CreateInstance<XRManagerSettings>();AssetDatabase.CreateAsset(manager,root+"/Manager.asset");}
        general.AssignedSettings=manager;general.InitManagerOnStart=true;per.SetSettingsForBuildTarget(BuildTargetGroup.Android,general);
        EditorBuildSettings.AddConfigObject(XRGeneralSettings.k_SettingsKey,per,true);
        if(!XRPackageMetadataStore.AssignLoader(manager,"UnityEngine.XR.OpenXR.OpenXRLoader",BuildTargetGroup.Android)) throw new Exception("OpenXR loader assignment failed");
        var settings=OpenXRSettings.GetSettingsForBuildTargetGroup(BuildTargetGroup.Android);
        if(settings==null) throw new Exception("OpenXR Android settings unavailable: open XR Plug-in Management once, then retry");
        bool touch=false,quest=false;
        foreach(var feature in settings.GetFeatures<UnityEngine.XR.OpenXR.Features.OpenXRFeature>()) {
            string name=feature.GetType().Name;
            if(name=="OculusTouchControllerProfile") {feature.enabled=true;touch=true;}
            if(name=="MetaQuestFeature") {feature.enabled=true;quest=true;}
        }
        if(!touch || !quest) throw new Exception("Required Oculus Touch/Meta Quest OpenXR feature missing");
        var scene=EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
        var go=new GameObject("OpenArm Native Sender");go.AddComponent<NativeSender>();
        var camera=new GameObject("Main Camera").AddComponent<Camera>();camera.tag="MainCamera";
        camera.clearFlags=CameraClearFlags.SolidColor;camera.backgroundColor=new Color(.04f,.07f,.1f);
        EditorSceneManager.SaveScene(scene,"Assets/NativeTeleop.unity");AssetDatabase.SaveAssets();
        Directory.CreateDirectory("Builds");
        var report=BuildPipeline.BuildPlayer(new BuildPlayerOptions {scenes=new[]{"Assets/NativeTeleop.unity"},locationPathName="Builds/OpenArmNative.apk",target=BuildTarget.Android,options=BuildOptions.None});
        if(report.summary.result!=BuildResult.Succeeded) throw new Exception("APK build failed: "+report.summary.result);
    }
}
